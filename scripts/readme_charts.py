"""The README charts as SVG, one light and one dark file each, from the numbers of scripts/compare_de.py.

    python scripts/readme_charts.py      # writes docs/img/*.svg

Speed and word errors are the means of the two voices of each model (30 test sentences, ONNX Runtime 1.32).
"""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"

MODELS = [  # name, note, highlight
    ("tiny-voca-de", "2 voices", True),
    ("apptor-tiny-tts", "without Vocos", False),
    ("apptor-tiny-tts", "with Vocos", False),
    ("Piper medium", "1 voice per file", False),
]
COLUMNS = [  # title, unit line, values per model, format
    ("Speed, 4 CPU threads", "x real time, text to audio", [270, 175, 108, 58], "{:.0f}x"),
    ("Speed, 1 CPU core", "x real time, text to audio", [124, 90, 47, 20], "{:.0f}x"),
    ("Model files", "MB, smaller is better", [19.5, 33.8, 50.5, 63.2], "{:.1f} MB"),
    ("Word errors", "% Whisper, lower is better", [5.4, 5.8, 6.6, 9.7], "{:.1f} %"),
]
TRAINING = [  # label, steps, detail
    ("Stage 1: recorded speech", 81_333, "22.2 h, Thorsten-Voice and HUI audiobooks, from random weights"),
    ("Stage 2: conversation", 23_000, "7.9 h, designed voices, 1,692 conversational lines and 2,799 other sentences"),
]

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8983", "grid": "#e4e3df",
              "accent": "#eb6834", "other": "#a3a29c", "accent2": "#f4a37f"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#8f8e88", "grid": "#33332f",
             "accent": "#d95926", "other": "#6b6a65", "accent2": "#a8461d"},
}
FONT = "font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif\""


def bar(x, y, width, height, color, radius=4):
    """A bar anchored at the left baseline with a rounded data end."""
    if width <= radius:
        return f'<rect x="{x}" y="{y}" width="{max(width, 1):.1f}" height="{height}" fill="{color}"/>'
    w = width - radius
    return (f'<path d="M{x},{y} h{w:.1f} a{radius},{radius} 0 0 1 {radius},{radius} v{height - 2 * radius} '
            f'a{radius},{radius} 0 0 1 -{radius},{radius} h-{w:.1f} z" fill="{color}"/>')


def text(x, y, content, color, size=13, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{content}</text>')


def comparison(theme):
    t = THEMES[theme]
    label_w, col_w, bar_max, top, row_h = 190, 168, 104, 62, 46
    width, height = label_w + col_w * len(COLUMNS), top + row_h * len(MODELS) + 8
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" {FONT}>',
             f'<rect width="{width}" height="{height}" fill="{t["surface"]}" rx="8"/>']
    for c, (title, unit, values, fmt) in enumerate(COLUMNS):
        x0 = label_w + c * col_w
        parts.append(text(x0, 26, title, t["ink"], 13, 600))
        parts.append(text(x0, 44, unit, t["muted"], 11))
        top_value = max(values)
        for r, value in enumerate(values):
            y = top + r * row_h
            length = bar_max * value / top_value
            highlight = MODELS[r][2]
            parts.append(bar(x0, y + 10, length, 14, t["accent"] if highlight else t["other"]))
            parts.append(text(x0 + length + 6, y + 22, fmt.format(value), t["ink"] if highlight else t["ink2"],
                              12, 700 if highlight else 400))
    for r, (name, note, highlight) in enumerate(MODELS):
        y = top + r * row_h
        parts.append(f'<line x1="16" x2="{width - 16}" y1="{y}" y2="{y}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(text(16, y + 20, name, t["ink"], 13, 700 if highlight else 500))
        parts.append(text(16, y + 36, note, t["muted"], 11))
    parts.append("</svg>")
    return "\n".join(parts)


def training(theme):
    t = THEMES[theme]
    width, left, right = 864, 16, 16
    total = sum(steps for _, steps, _ in TRAINING)
    span = width - left - right
    height = 132
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" {FONT}>',
             f'<rect width="{width}" height="{height}" fill="{t["surface"]}" rx="8"/>',
             text(left, 26, f"Training: {total:,} steps", t["ink"], 13, 600),
             text(left, 44, "one model, two stages; the second replaced the voices and the way they speak", t["muted"], 11)]
    x = left
    for i, (label, steps, detail) in enumerate(TRAINING):
        w = span * steps / total - (2 if i == 0 else 0)
        color = t["other"] if i == 0 else t["accent"]
        parts.append(f'<rect x="{x:.1f}" y="58" width="{w:.1f}" height="16" fill="{color}" rx="3"/>')
        anchor_x = x if i == 0 else x + w
        anchor = "start" if i == 0 else "end"
        parts.append(text(anchor_x, 94, f"{label}, {steps:,} steps", t["ink"], 12, 600, anchor))
        parts.append(text(anchor_x, 112, detail, t["ink2"], 11, 400, anchor))
        x += w + 2
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"compare-{theme}.svg").write_text(comparison(theme) + "\n", encoding="utf-8")
        (OUT / f"training-{theme}.svg").write_text(training(theme) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
