# tiny-voca-de: data, sources and licences

## Code

[tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m, Apache-2.0. This repository adds the German
front end (`src/tiny_voca/text_de.py`, `src/tiny_voca/de_symbols.json`, `tools/espeak-de.mjs`), German data
tools (`tools/prepare_de.py`, `tools/de_inventory.py`, `tools/eval_de.py`) and the synthetic-set pipeline
(`voice-design/`).

## Stage 1: recorded German speech (from random weights, 81,333 steps)

| Slot | Source | Licence | Where the licence is stated |
|---|---|---|---|
| male | [Thorsten-Voice](https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full) TV-2022.10-Neutral, Thorsten Müller, one speaker, 44.1 kHz | CC0-1.0 | dataset card |
| female | [HUI-Audio-Corpus-German](https://github.com/iisys-hof/HUI-Audio-Corpus-German), speaker Hokuspokus, clean subset (LibriVox readings of public-domain books) | CC0 | Table 1 of Puchtler et al., "HUI-Audio-Corpus-German", KI 2021, [arXiv:2106.06309](https://arxiv.org/abs/2106.06309) |

The HUI repository itself is Apache-2.0; that covers its pipeline code. The audio is stated as CC0 in the paper.

Processing (`tools/prepare_de.py`): mono, 44.1 kHz to 24 kHz (soxr_hq), silence trimmed (top_db 40, 0.15 s kept),
loudness -20 dBFS RMS with the peak under -1 dBFS; clips that clip, are shorter than 1 s or longer than 20 s, or
are read at an implausible rate are dropped. Features as upstream, except pYIN pitch at 0.2 semitones instead
of 0.1 (about 12x faster). Per speaker 120 validation and 80 test clips.

## Stage 2: synthetic conversational speech (fine-tune, 23,000 steps)

The voices that ship (`DE-F`, `DE-M`) come only from this stage; they replace the stage-1 speakers in the two
speaker slots.

- **Voice design**: Qwen3-TTS 1.7B VoiceDesign (`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0),
  `voice-design/probe.py`. The voices are described by their qualities only (age range, timbre, manner of
  speaking, recording setting); no real person and no existing product voice is named or imitated. One take per
  voice was kept as the reference clip: `voice-design/references/f-dry-5.wav` (`DE-F`) and `m-warm-2.wav` (`DE-M`).
- **Texts** (`voice-design/build_texts.py`, 4,491 sentences, about 320,000 characters): conversational lines and
  templates written for this project (assistant replies, questions, apologies, numbers, times, dates, money),
  plus Thorsten-Voice texts (CC0) and HUI texts (Projekt Gutenberg, public domain). Numbers, dates and times are
  spelled out before synthesis, so the recording says exactly what the phonemizer sees. Shuffled with a fixed
  seed; 40 sentences for validation, 30 for test, the rest for training.
- **Recordings** (`voice-design/generate.py`, after `scripts/generate_audio.py` of the English model): Qwen3-TTS
  1.7B Base (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, Apache-2.0) speaks every sentence in both voices by cloning the
  reference clip, batches of eight.
- **Screening**: faster-whisper small (MIT), language de; both texts spelled out and compared; at most 20 % word
  error, one retry for failures, peak normalised to 0.95. 8,639 of 8,982 clips passed (10.3 hours).
- **Alignment**: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0) forced alignment; 7,048 training clips
  (7.9 hours) passed its checks. Most rejections were male clips whose vowels the pitch tracker did not mark as
  voiced.

## Phonemes

Training used eSpeak NG 1.52-dev, the WebAssembly build of npm `espeak-ng` 1.0.2 (GPL-3.0-or-later), run as an
external program through `tools/espeak-de.mjs` with `--phonout out --sep=_ -q -b 1 --ipa -v de`. That build
prints `??` for eSpeak's German phoneme `UR` (as in "durch"); the script maps it to `ʊɐ`.

At run time the default is the eSpeak NG 1.52.0 library from the `espeakng-loader` package, called in-process
(`espeak_TextToPhonemes`, IPA, `_` between phonemes). It writes short ü as `ʏ` where the training build writes
`y`, so `ʏ` is mapped to `y`. After that the two agree on 9,445 of the 9,582 phrases of the training text
(98.6 %); the rest are small stress and dictionary differences of the newer version.

eSpeak NG output is used as text labels only; no eSpeak code or data is part of the weights.

## Evaluation (not part of the model)

faster-whisper small, German, on the 30 test sentences; `scripts/compare_de.py`, results in the README.
