"""Time an ONNX export on the CPU.

    TINY_VOCA_FRONTEND=de python speed_onnx.py model.onnx [--threads 4 1] [--runs 10] [--wavs DIR]

One sentence per voice: a warm-up call, then ``--runs`` timed calls with
default session options apart from the thread count. Prints the mean and the
best time as multiples of real time. ``model.json`` must sit next to the model.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import onnxruntime as ort

from tiny_voca.text import phonemize

TEXT = "Weißt du was? Ich finde, wir sind für heute richtig weit gekommen. Morgen machen wir mit dem Menü weiter."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 1])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--wavs", type=Path, help="Write the audio of each voice here")
    args = parser.parse_args()
    details = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    phones = phonemize(args.text)
    one = lambda value: np.array([value], dtype=np.float32)
    print(f"{args.model.name}: {args.model.stat().st_size / 1e6:.1f} MB, {len(phones)} tokens, onnxruntime {ort.__version__}")
    for threads in args.threads:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
        for voice, name in enumerate(details["voices"]):
            feed = {"tokens": np.array([phones.ids], dtype=np.int64), "stress": np.array([phones.stress], dtype=np.int64),
                    "voice": np.array([voice], dtype=np.int64), "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)}
            session.run(None, feed)
            times = []
            for _ in range(args.runs):
                start = time.perf_counter()
                audio = session.run(None, feed)[0]
                times.append(time.perf_counter() - start)
            seconds = audio.shape[1] / details["sample_rate"]
            print(f"  threads={threads} {name}: {seconds / statistics.mean(times):.0f}x real time "
                  f"(best {seconds / min(times):.0f}x, {1000 * statistics.mean(times):.1f} ms for {seconds:.2f} s)")
            if args.wavs:
                import soundfile as sf
                args.wavs.mkdir(parents=True, exist_ok=True)
                sf.write(args.wavs / f"{args.model.stem}-{name}.wav", audio[0], details["sample_rate"])


if __name__ == "__main__":
    main()
