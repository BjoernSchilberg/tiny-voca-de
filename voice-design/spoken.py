"""German text as it is spoken: normalize_de, then every remaining number in words.

Used both for the teacher's input and for comparing Whisper's transcript, so "14:30 Uhr", "49 Euro"
and "vierzehn Uhr dreißig" all meet in the same form.
"""
import re

from tiny_voca.text_de import cardinal, normalize_de

_DECIMAL = re.compile(r"\b(\d+),(\d+)\b")
_NUMBER = re.compile(r"\b\d+\b")


def spoken_de(text):
    end = text.rstrip()[-1:] if text.rstrip()[-1:] in ".!?" else ""
    text = normalize_de(text)
    text = _DECIMAL.sub(lambda m: f"{cardinal(int(m[1]))} Komma " + " ".join(cardinal(int(d)) for d in m[2]), text)
    text = _NUMBER.sub(lambda m: cardinal(int(m[0])), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text + end if end and not text.endswith(end) else text   # the ordinal date rule eats a final period


_WORD = re.compile(r"[a-zäöüß]+")


def words_de(text):
    return _WORD.findall(spoken_de(text).lower().replace("ß", "ss"))
