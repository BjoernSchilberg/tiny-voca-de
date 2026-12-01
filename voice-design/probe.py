"""First probe for the synthetic German set: a few designed voice candidates, each reading the same lines.

Voices are designed from descriptions of qualities only (no real person, no existing product voice).
Usage: python voice-design/probe.py [voice ...]   Output: voice-design/probe-out/<voice>-<n>.wav and index.txt with the texts.
"""
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

OUT = Path("voice-design/probe-out")
OUT.mkdir(parents=True, exist_ok=True)

VOICES = {
    "f-warm": "A woman in her early thirties speaking natural, relaxed conversational German. Warm, bright, "
              "slightly smiling voice, lively intonation that rises and falls naturally, small audible breaths, "
              "sounds like she is talking to a friend, not reading. Close microphone, quiet room.",
    "f-dry": "A woman in her late twenties with a clear, slightly husky voice, speaking casual German with dry humour. "
             "Expressive and spontaneous, natural pauses and emphasis, relaxed tempo, sounds genuinely engaged. "
             "Close microphone, quiet room.",
    "m-warm": "A man in his early thirties with a warm, mid-low voice speaking natural, relaxed conversational German. "
              "Friendly and expressive, varied intonation, light laughter in the voice when something is funny, "
              "sounds like a helpful colleague talking, not reading. Close microphone, quiet room.",
    "m-calm": "A man in his late thirties with a calm, soft, resonant voice speaking natural German. Thoughtful and "
              "attentive, expressive but unhurried, natural hesitations and emphasis, intimate and close, never "
              "announcer-like. Close microphone, quiet room.",
}

LINES = [
    "Mach ich, ich vergrößere die Überschrift.",
    "Fertig. Die Headline ist jetzt größer und steht auf zwei Zeilen. Soll sie auch fetter werden?",
    "Hm, das hat nicht geklappt, die Datei ist gerade gesperrt.",
    "Oh, das sieht richtig gut aus! Ich würd nur das Blau ein bisschen ruhiger machen, was meinst du?",
    "Moment, ich schau kurz nach. Ah, da ist es ja.",
]

only = sys.argv[1:] or list(VOICES)
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0",
                                      dtype=torch.bfloat16, attn_implementation="sdpa")
with open(OUT / "index.txt", "w") as index:
    for n, line in enumerate(LINES, 1):
        index.write(f"{n}: {line}\n")
for name in only:
    for n, line in enumerate(LINES, 1):
        start = time.time()
        wavs, rate = model.generate_voice_design(text=line, instruct=VOICES[name], language="German")
        sf.write(OUT / f"{name}-{n}.wav", wavs[0], rate)
        took = time.time() - start
        print(f"{name}-{n}: {len(wavs[0]) / rate:.1f} s audio in {took:.1f} s", flush=True)
