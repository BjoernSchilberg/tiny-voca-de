"""Parallel acoustic preparation for the German corpora (same output format as
``tiny_voca.prepare``): Thorsten-Voice 2022.10 (HF parquet) and one HUI speaker
(zip from opendata.iisys.de).

Per clip: decode, mono, resample to 24 kHz (soxr high quality), trim leading and
trailing silence to 0.15 s, normalise loudness to -20 dBFS RMS with the peak
held below -1 dBFS, filter (1-16 s, speech rate, clipping, empty text), then the
upstream ``extract`` (log-mel, pYIN pitch, energy).

    python tools/prepare_de.py --output data/features --workers 28 \
        --thorsten data/raw/thorsten-2022.10 --hui data/raw/hui-hokuspokus/Hokuspokus_Clean.zip \
        --hui-hours 16
"""

import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import zipfile

import numpy as np
import soundfile as sf

SPLIT_SIZES = {"validation": 120, "test": 80}   # per speaker
MIN_SECONDS, MAX_SECONDS = 1.0, 20.0
TARGET_RMS_DB, PEAK_DB = -20.0, -1.0
# pYIN pitch resolution in semitones. Upstream uses librosa's default 0.1; its dense
# Viterbi makes that about 12x slower (31 s vs 2.5 s for 15 s of speech), so this
# corpus uses 0.2 (20-cent bins). Recorded in features.json.
PYIN_RESOLUTION = 0.2


def thorsten_rows(folder, speaker):
    import pyarrow.parquet as pq
    for path in sorted(Path(folder).glob("*.parquet")):
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(batch_size=64, columns=["audio", "id", "text", "comment", "style"]):
            for row in batch.to_pylist():
                if row.get("style") not in (None, "neutral"):
                    continue
                yield {"id": "thorsten-" + row["id"], "text": row["text"], "speaker": speaker, "audio": row["audio"]["bytes"],
                       "provenance": {"origin": "Thorsten-Voice TV-2022.10-Neutral", "source_license": "CC0-1.0",
                                      "source_url": "https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full",
                                      "source_id": row["id"], "comment": row.get("comment") or ""}}


def hui_rows(zip_path, speaker, hours, seed=7):
    archive = zipfile.ZipFile(zip_path)
    names = set(archive.namelist())
    items = []
    for meta in sorted(n for n in names if n.endswith("metadata.csv")):
        base = meta.rsplit("/", 1)[0]
        for line in archive.read(meta).decode("utf-8").splitlines():
            parts = line.split("|")
            if len(parts) < 2:
                continue
            wav = f"{base}/wavs/{parts[0]}.wav"
            if wav in names:
                items.append((wav, parts[1].strip(), base))
    random.Random(seed).shuffle(items)
    budget = hours * 3600 if hours else math.inf
    used = 0.0
    for wav, text, base in items:
        if used >= budget:
            break
        info = archive.getinfo(wav)
        used += max(0.0, (info.file_size - 44) / (44100 * 2))  # 16-bit mono 44.1 kHz estimate
        yield {"id": "hui-" + wav.replace("/", "-")[:-4], "text": text, "speaker": speaker, "zip": str(zip_path), "member": wav,
               "provenance": {"origin": "HUI-Audio-Corpus-German clean / " + base.split("/")[0], "source_license": "CC0-1.0",
                              "source_url": "https://opendata.iisys.de/dataset/hui-audio-corpus-german/",
                              "source_id": wav, "book": base}}


def synth_rows(root):
    """Synthetic set from voice-design/generate.py: accepted clips with their own split (by sentence)."""
    for line in (Path(root) / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        yield {"id": "synth-" + r["id"], "text": r["text"], "speaker": r["voice_id"], "file": str(Path(root) / r["audio"]),
               "split": r["split"],
               "provenance": {"origin": "synthetic: " + r["origin"], "teacher_model": r["teacher_model"],
                              "reference_audio": r["reference_audio"], "source_license": r["source_license"],
                              "source_url": r["source_url"], "source_id": r["text_id"], "category": r["category"]}}


_zip_cache = {}


def load_audio(row):
    if "audio" in row:
        return sf.read(io.BytesIO(row["audio"]), dtype="float32", always_2d=True)
    if "file" in row:
        return sf.read(row["file"], dtype="float32", always_2d=True)
    archive = _zip_cache.get(row["zip"]) or _zip_cache.setdefault(row["zip"], zipfile.ZipFile(row["zip"]))
    return sf.read(io.BytesIO(archive.read(row["member"])), dtype="float32", always_2d=True)


def condition(wave, rate, target):
    import librosa
    wave = wave.mean(axis=1)
    if rate != target:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=target, res_type="soxr_hq")
    frame = 512
    _, (start, end) = librosa.effects.trim(wave, top_db=40, frame_length=frame, hop_length=128)
    pad = int(0.15 * target)
    wave = wave[max(0, start - pad): min(len(wave), end + pad)]
    rms = float(np.sqrt(np.mean(wave ** 2)) + 1e-9)
    wave = wave * (10 ** (TARGET_RMS_DB / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    limit = 10 ** (PEAK_DB / 20)
    if peak > limit:
        wave = wave * (limit / peak)
    return wave.astype(np.float32)


def work(job):
    import functools
    import librosa
    import torch
    from tiny_voca.config import Config
    from tiny_voca.prepare import MIN_FRAMES, extract
    if not getattr(librosa.pyin, "_tiny_voca_de", False):
        patched = functools.partial(librosa.pyin, resolution=PYIN_RESOLUTION)
        patched._tiny_voca_de = True
        librosa.pyin = patched
    row, split, output, config_dict = job
    c = Config.from_dict(config_dict)
    try:
        text = re.sub(r"\s+", " ", row["text"]).strip()
        if not text or not re.search(r"[A-Za-zÄÖÜäöüß]", text):
            raise ValueError("empty text")
        raw, rate = load_audio(row)
        if np.max(np.abs(raw)) >= 0.999 and np.mean(np.abs(raw) >= 0.999) > 1e-4:
            raise ValueError("clipped recording")
        wave = condition(raw, rate, c.sample_rate)
        seconds = len(wave) / c.sample_rate
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(f"duration {seconds:.2f}s outside limits")
        letters = len(re.findall(r"[A-Za-zÄÖÜäöüß]", text))
        if not 5 <= letters / seconds <= 25:
            raise ValueError(f"implausible speaking rate {letters / seconds:.1f} letters/s")
        frames = math.ceil(len(wave) / c.hop)
        if not MIN_FRAMES <= frames <= c.max_frames:
            raise ValueError("frames outside admission limits")
        sample = extract(wave, c)
        sample.update(speaker=c.speakers.index(row["speaker"]))
        name = hashlib.sha256(row["id"].encode()).hexdigest() + ".pt"
        target = Path(output) / split / name
        torch.save(sample, str(target) + ".tmp")
        os.replace(str(target) + ".tmp", target)
        return {"ok": True, "entry": {"id": row["id"], "path": f"{split}/{name}", "acoustic": c.acoustic_fingerprint,
                                      "text_hash": hashlib.sha256(text.encode()).hexdigest(), "text": text,
                                      "speaker": row["speaker"], "source_file": row["provenance"]["origin"], "frames": frames,
                                      "provenance": row["provenance"]}}
    except Exception as error:  # noqa: BLE001 - every bad clip becomes a reject record
        return {"ok": False, "reject": {"id": row["id"], "split": split, "reason": f"{type(error).__name__}: {error}"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thorsten", type=Path)
    parser.add_argument("--hui", type=Path)
    parser.add_argument("--hui-hours", type=float, default=16)
    parser.add_argument("--synth", type=Path, help="Root of the synthetic set (manifest.jsonl, audio/); keeps its splits")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, help="Rows per speaker (smoke test)")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    from tiny_voca.config import Config
    c = Config.from_dict(json.loads(args.config.read_text()))
    f_name, m_name = c.speakers
    rows = []
    if args.hui:
        rows.append(list(hui_rows(args.hui, f_name, args.hui_hours)))
    if args.thorsten:
        rows.append(list(thorsten_rows(args.thorsten, m_name)))
    jobs = []
    if args.synth:
        jobs += [(row, row["split"], str(args.output), c.to_dict()) for row in synth_rows(args.synth)]
    for group in rows:
        random.Random(11).shuffle(group)
        if args.limit:
            group = group[: args.limit]
        cut_v, cut_t = SPLIT_SIZES["validation"], SPLIT_SIZES["validation"] + SPLIT_SIZES["test"]
        if args.limit:
            cut_v, cut_t = max(2, args.limit // 20), max(4, args.limit // 10)
        for index, row in enumerate(group):
            split = "validation" if index < cut_v else "test" if index < cut_t else "train"
            jobs.append((row, split, str(args.output), c.to_dict()))
    del rows
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        (args.output / split).mkdir(exist_ok=True)
    (args.output / "features.json").write_text(json.dumps({"fingerprint": c.acoustic_fingerprint, "fields": c.acoustic_config,
        "pyin_resolution": PYIN_RESOLUTION, "loudness": {"rms_db": TARGET_RMS_DB, "peak_db": PEAK_DB}, "trim_top_db": 40}))
    print("features.json written", flush=True)
    streams = {s: (args.output / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "validation", "test")}
    rejects = (args.output / "rejected.jsonl").open("w", encoding="utf-8")
    counts = {s: [0, 0] for s in streams}
    keys = {s: 0 for s in streams}
    context = mp.get_context("spawn")
    with context.Pool(args.workers, maxtasksperchild=400) as pool:
        for done, result in enumerate(pool.imap_unordered(work, jobs, chunksize=4), 1):
            if result["ok"]:
                entry = result["entry"]
                split = entry["path"].split("/")[0]
                entry = {"record_key": f"0:{keys[split]}", **entry}
                keys[split] += 1
                streams[split].write(json.dumps(entry, ensure_ascii=False) + "\n")
                counts[split][0] += 1
            else:
                rejects.write(json.dumps(result["reject"], ensure_ascii=False) + "\n")
                counts[result["reject"]["split"]][1] += 1
            if done % 500 == 0:
                print(json.dumps({"done": done, "of": len(jobs), "counts": counts}), flush=True)
    for split, stream in streams.items():
        stream.close()
        accepted, rejected = counts[split]
        (args.output / f"{split}.preparation.json").write_text(json.dumps(
            {"identity": {"acoustic": c.acoustic_fingerprint, "tool": "tools/prepare_de.py", "speakers": list(c.speakers)},
             "complete": True, "accepted": accepted, "rejected": rejected}))
    rejects.close()
    print(json.dumps({"finished": True, "counts": counts}), flush=True)


if __name__ == "__main__":
    main()
