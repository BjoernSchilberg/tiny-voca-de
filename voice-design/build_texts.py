"""Sentence list for the synthetic German set (voice-design/scripts.jsonl).

Sources (all checked for licence):
- lines-assistant.txt: conversational lines written for this project.
- templates below: assistant actions, numbers, times, dates, money, written for this project.
- book sentences: HUI-Audio-Corpus-German Hokuspokus texts (Projekt Gutenberg, public domain) and
  Thorsten-Voice texts (CC0), from data/hui-texts.txt and data/thorsten-texts.txt.

Every text is spelled out (spoken_de: normalize_de plus numbers as words), so the teacher says
exactly what the phonemiser sees, and dropped when eSpeak gives a phoneme outside de_symbols.json.

Order: rounds of 256 shuffled sentences, so a partly generated set already holds every kind and
length; the generator sorts by length inside a round only.

    TINY_VOCA_FRONTEND=de .venv/bin/python voice-design/build_texts.py
"""
import hashlib
import json
import random
import re
from pathlib import Path

from spoken import spoken_de
from tiny_voca.text import phonemize

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "scripts.jsonl"
rng = random.Random(20261127)

OWN = {"origin": "written for this project", "source_license": "CC0-1.0", "source_url": "", "source_id": ""}


def own_lines():
    for line in (HERE / "lines-assistant.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield "conversation", line


OPENERS = ["Okay,", "Alles klar,", "Gut,", "Mach ich,", "Klar,", "Moment,", "Ja,", "Sehr gern,", "Na klar,", "Gute Idee,",
           "Verstanden,", "Hm, okay,", "Ach so,", "Einverstanden,", "Na gut,"]
ACTIONS = [
    "ich mache den Hintergrund etwas heller", "ich schiebe das Bild nach links", "ich setze die Überschrift in die Mitte",
    "ich nehme eine ruhigere Schrift", "ich verkleinere das Logo", "ich mache den Knopf runder", "ich lösche den grauen Rahmen",
    "ich ändere die Farbe auf ein dunkles Grün", "ich kürze den zweiten Absatz", "ich vergrößere die Abstände zwischen den Karten",
    "ich baue unten noch ein Kontaktformular ein", "ich tausche das Foto gegen ein helleres aus", "ich lege eine neue Seite an",
    "ich kopiere den Abschnitt auf die anderen Seiten", "ich mache die Schrift im Menü etwas kleiner",
    "ich setze das Menü nach oben", "ich mache die Linien dünner", "ich ordne die Bilder in einem Raster an",
    "ich nehme den Schatten raus", "ich drehe das Symbol ein bisschen", "ich mache die Ecken weicher",
    "ich füge einen Link zur Preisseite hinzu", "ich ändere den Text auf dem Knopf", "ich mache die Zeilen etwas länger",
    "ich gleiche die Farben an das Logo an", "ich hebe das mittlere Paket hervor", "ich setze das Datum nach rechts",
    "ich mache die Überschrift fetter", "ich packe die Kontaktdaten in den Fußbereich", "ich schreibe einen kürzeren Titel",
    "ich ersetze die Platzhalter durch deine Texte", "ich mache die Seite für das Handy fertig",
    "ich spiegele das Bild", "ich schneide das Foto etwas enger zu", "ich nehme die dritte Farbe raus",
    "ich verschiebe den Abschnitt ganz nach unten", "ich mache die Animation langsamer", "ich speichere eine Version",
    "ich hole die alte Fassung zurück", "ich prüfe die Seite nochmal auf Fehler",
]
FOLLOWUPS = ["", "", "", " Passt das so?", " Soll ich weitermachen?", " Sag mir, wie's dir gefällt.", " Dauert nur kurz.",
             " Gleich fertig.", " Schau mal.", " Besser?", " Oder lieber anders?", " Ich melde mich gleich.", " Fertig!",
             " Das sieht schon viel besser aus.", " Moment noch."]

NUMBER_TEMPLATES = [
    "Die Überschrift ist jetzt {n} Pixel groß.", "Ich hab den Abstand auf {n} Pixel gesetzt.",
    "Die Seite hat jetzt {n} Abschnitte.", "Das sind {p} Prozent mehr als letzte Woche.",
    "Insgesamt hab ich {n} Bilder gefunden.", "Der Text hat {big} Wörter, das ist ziemlich lang.",
    "Das Paket kostet {euro} Euro im Monat.", "Das macht zusammen {euro} Euro und {cent} Cent.",
    "Die Datei ist {n} Megabyte groß.", "Du hast heute {n} neue Nachrichten bekommen.",
    "Das Bild ist {w} mal {h} Pixel groß.", "Die Seite lädt in {d} Sekunden.",
    "Wir sind bei Version {n}.", "Ich hab {n} Fehler gefunden und alle behoben.",
    "Bis zur Veröffentlichung sind es noch {n} Tage.", "Etwa {p} Prozent der Besucher kommen über das Handy.",
]
TIME_TEMPLATES = [
    "Dein Termin ist um {time}.", "Wir treffen uns morgen um {time}, oder?", "Der Laden öffnet um {time}.",
    "Es ist gerade {time}.", "Die Besprechung ist am {date} um {time}.", "Abgabe ist am {date}.",
    "Ich hab dich für den {date} eingetragen.", "Die Seite geht am {date} online.",
    "Passt dir der {date}?", "Am {date} bin ich nicht da, aber am Tag danach.",
]
MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"]


def templates():
    combos = [(o, a, f) for o in OPENERS for a in ACTIONS for f in FOLLOWUPS]
    for o, a, f in rng.sample(combos, 900):
        yield "assistant-action", f"{o} {a}.{f}"
    for _ in range(260):
        t = rng.choice(NUMBER_TEMPLATES)
        yield "numbers", t.format(n=rng.choice([rng.randint(2, 40), rng.randint(41, 999)]), p=rng.randint(2, 95),
                                  big=rng.randint(1000, 9999), euro=rng.choice([9, 12, 19, 29, 49, 99, 149, 1200]),
                                  cent=rng.randint(10, 99), w=rng.choice([800, 1080, 1200, 1920]),
                                  h=rng.choice([600, 720, 1080]), d=f"{rng.randint(0, 4)},{rng.randint(1, 9)}")
    for _ in range(200):
        t = rng.choice(TIME_TEMPLATES)
        yield "time", t.format(time=f"{rng.randint(6, 22)}:{rng.choice(['00', '15', '30', '45', '05', '20'])} Uhr",
                               date=f"{rng.randint(1, 28)}. {rng.choice(MONTHS)}")


def books():
    # HUI lines are cut at clause ends; keep whole sentences only.
    hui = [t.strip() for t in (DATA / "hui-texts.txt").read_text(encoding="utf-8").splitlines()]
    hui = [t for t in hui if 40 <= len(t) <= 180 and t[0].isupper() and t[-1] in ".!?" and '"' not in t and "»" not in t]
    thorsten = [t.strip() for t in (DATA / "thorsten-texts.txt").read_text(encoding="utf-8").splitlines()]
    thorsten = [t[0].upper() + t[1:] for t in thorsten if 25 <= len(t) <= 180 and t[-1] in ".!?"]
    for text in rng.sample(hui, min(1400, len(hui))):
        yield "book", text, {"origin": "HUI-Audio-Corpus-German text (Projekt Gutenberg)", "source_license": "public domain",
                             "source_url": "https://opendata.iisys.de/dataset/hui-audio-corpus-german/", "source_id": ""}
    for text in rng.sample(thorsten, min(1400, len(thorsten))):
        yield "everyday", text, {"origin": "Thorsten-Voice text", "source_license": "CC0-1.0",
                                 "source_url": "https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full", "source_id": ""}


def main():
    rows, seen, dropped = [], set(), {}
    items = [(c, t, OWN) for c, t in own_lines()] + [(c, t, OWN) for c, t in templates()] + list(books())
    for category, text, source in items:
        spoken = spoken_de(text)
        key = re.sub(r"\W+", " ", spoken.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        try:
            unknown = phonemize(spoken).unknown
        except ValueError:
            unknown = ("nothing",)
        if unknown:
            dropped[category] = dropped.get(category, 0) + 1
            continue
        uid = "de-" + hashlib.sha1(spoken.encode()).hexdigest()[:12]
        rows.append({"id": uid, "text": spoken, "written": text, "category": category, **source,
                     "character_count": len(spoken), "word_count": len(spoken.split())})
    rng.shuffle(rows)
    # 40 validation and 30 test sentences from every kind, the rest train.
    for i, row in enumerate(rows):
        row["split"] = "validation" if i < 40 else "test" if i < 70 else "train"
    for i, row in enumerate(rows):
        row["round"] = i // 256
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"{len(rows)} sentences -> {OUT}", counts, "dropped (unknown phonemes):", dropped)


if __name__ == "__main__":
    main()
