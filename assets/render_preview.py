#!/usr/bin/env python3
"""Render NiX's animated README concept preview.

This is documentation artwork, not NiX output or a scientific validation figure.
The traces are synthetic and the labels illustrate the intended artifact taxonomy.

Usage:
    python3 -m pip install Pillow
    python3 assets/render_preview.py
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 1100, 600
SCALE = 2
FRAMES = 48
FRAME_DURATION_MS = 80
OUTPUT = Path(__file__).with_name("nix-preview.gif")
POSTER = Path(__file__).with_name("nix-preview.png")

BG_TOP = (5, 9, 22)
BG_BOTTOM = (10, 16, 34)
PANEL = (12, 21, 41)
PANEL_BORDER = (36, 52, 78)
TEXT = (235, 244, 255)
MUTED = (131, 149, 177)
CYAN = (54, 225, 238)
VIOLET = (167, 139, 250)
ROSE = (251, 113, 133)
AMBER = (251, 191, 36)
ORANGE = (251, 146, 60)
GRID = (25, 39, 62)

EVENTS = (
    {"name": "EYE", "start": 1.30, "end": 2.10, "color": VIOLET},
    {"name": "MUSCLE", "start": 3.45, "end": 4.35, "color": ROSE},
    {"name": "MOTION", "start": 5.05, "end": 5.95, "color": AMBER},
    {"name": "FAULT", "start": 6.75, "end": 7.50, "color": ORANGE},
)


def mix(a, b, amount):
    amount = max(0.0, min(1.0, amount))
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


def font(size, bold=False, mono=False):
    if mono:
        candidates = [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size * SCALE)
        except OSError:
            pass
    return ImageFont.load_default()


class Canvas:
    def __init__(self, image):
        self.image = image
        self.draw = ImageDraw.Draw(image)

    @staticmethod
    def coords(values):
        return tuple(round(value * SCALE) for value in values)

    def rectangle(self, box, fill, outline=None, width=1):
        self.draw.rectangle(
            self.coords(box), fill=fill, outline=outline, width=width * SCALE
        )

    def rounded(self, box, radius, fill, outline=None, width=1):
        self.draw.rounded_rectangle(
            self.coords(box),
            radius=radius * SCALE,
            fill=fill,
            outline=outline,
            width=width * SCALE,
        )

    def line(self, points, fill, width=1, joint="curve"):
        scaled = [(round(x * SCALE), round(y * SCALE)) for x, y in points]
        self.draw.line(scaled, fill=fill, width=max(1, round(width * SCALE)), joint=joint)

    def ellipse(self, box, fill, outline=None, width=1):
        self.draw.ellipse(
            self.coords(box), fill=fill, outline=outline, width=width * SCALE
        )

    def polygon(self, points, fill):
        self.draw.polygon(
            [(round(x * SCALE), round(y * SCALE)) for x, y in points], fill=fill
        )

    def text(self, xy, value, size, fill=TEXT, bold=False, mono=False, anchor=None):
        self.draw.text(
            self.coords(xy),
            value,
            font=font(size, bold=bold, mono=mono),
            fill=fill,
            anchor=anchor,
        )

    def pill(self, x, y, label, color, width=None):
        text_width = self.draw.textlength(label, font=font(10, bold=True)) / SCALE
        width = width or text_width + 22
        self.rounded((x, y, x + width, y + 24), 12, mix(PANEL, color, 0.13), mix(PANEL_BORDER, color, 0.45))
        self.text((x + width / 2, y + 12), label, 10, color, bold=True, anchor="mm")
        return width


def background():
    image = Image.new("RGBA", (WIDTH * SCALE, HEIGHT * SCALE), BG_TOP + (255,))
    canvas = Canvas(image)
    for y in range(HEIGHT * SCALE):
        color = mix(BG_TOP, BG_BOTTOM, y / (HEIGHT * SCALE))
        canvas.draw.line((0, y, WIDTH * SCALE, y), fill=color + (255,))

    glow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse(
        (-180 * SCALE, -210 * SCALE, 470 * SCALE, 390 * SCALE),
        fill=(0, 198, 255, 42),
    )
    glow_draw.ellipse(
        (730 * SCALE, -180 * SCALE, 1280 * SCALE, 340 * SCALE),
        fill=(127, 82, 255, 38),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(100 * SCALE))
    image = Image.alpha_composite(image, glow)
    canvas = Canvas(image)

    for x in range(0, WIDTH, 40):
        canvas.line(((x, 0), (x, HEIGHT)), mix(BG_BOTTOM, GRID, 0.26), 0.5)
    for y in range(0, HEIGHT, 40):
        canvas.line(((0, y), (WIDTH, y)), mix(BG_BOTTOM, GRID, 0.26), 0.5)

    rng = random.Random(17)
    for _ in range(40):
        x, y = rng.randrange(20, WIDTH - 20), rng.randrange(15, 180)
        radius = rng.choice((0.5, 0.7, 1.0))
        canvas.ellipse((x - radius, y - radius, x + radius, y + radius), mix(MUTED, CYAN, rng.random() * 0.4))
    return image


STATIC_BACKGROUND = background()


def draw_logo(canvas):
    cx, cy = 60, 51
    canvas.ellipse((39, 30, 81, 72), mix(BG_BOTTOM, CYAN, 0.14), mix(PANEL_BORDER, CYAN, 0.65), 1)
    nodes = ((50, 43), (67, 39), (70, 56), (53, 62))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
    for a, b in edges:
        canvas.line((nodes[a], nodes[b]), mix(MUTED, CYAN, 0.65), 1.2)
    for index, (x, y) in enumerate(nodes):
        color = VIOLET if index == 2 else CYAN
        canvas.ellipse((x - 3, y - 3, x + 3, y + 3), color)
    canvas.text((94, 28), "NiX", 34, TEXT, bold=True)
    canvas.line(((174, 33), (174, 68)), PANEL_BORDER, 1)
    canvas.text((191, 35), "NEURALLY INTELLIGENT", 11, MUTED, bold=True, mono=True)
    canvas.text((191, 53), "EXAMINER", 11, CYAN, bold=True, mono=True)


def smoothstep(edge0, edge1, value):
    if edge0 == edge1:
        return float(value >= edge1)
    t = max(0.0, min(1.0, (value - edge0) / (edge1 - edge0)))
    return t * t * (3 - 2 * t)


def gaussian(t, center, width):
    return math.exp(-0.5 * ((t - center) / width) ** 2)


def window(t, start, end, feather=0.12):
    return smoothstep(start, start + feather, t) * (1 - smoothstep(end - feather, end, t))


def signal(t, channel):
    phase = channel * 0.71
    value = (
        4.7 * math.sin(math.tau * (1.35 + channel * 0.08) * t + phase)
        + 2.4 * math.sin(math.tau * 3.1 * t + phase * 1.7)
        + 1.1 * math.sin(math.tau * 7.4 * t + 0.4 * channel)
    )
    blink = gaussian(t, 1.69, 0.16) - 0.40 * gaussian(t, 1.94, 0.11)
    value += blink * (31 if channel == 0 else 11 if channel == 1 else 5)
    muscle = window(t, 3.45, 4.35, 0.15)
    value += muscle * (
        (10.5 * math.sin(math.tau * 18.5 * t) + 5.5 * math.sin(math.tau * 27.0 * t))
        * (1.0 if channel == 1 else 0.30)
    )
    motion = window(t, 5.05, 5.95, 0.20)
    value += motion * (17 * math.sin(math.tau * 0.95 * t + 0.5) + 7 * math.sin(math.tau * 4.3 * t))
    if channel == 2 and 6.75 <= t <= 7.50:
        value = 0.7 * math.sin(math.tau * 3 * t)
    return value


def draw_card(canvas, x, title, step, accent):
    canvas.rounded((x, 198, x + 485, 498), 18, PANEL, PANEL_BORDER, 1)
    canvas.text((x + 24, 216), step, 10, accent, bold=True, mono=True)
    canvas.text((x + 24, 237), title, 21, TEXT, bold=True)
    canvas.line(((x + 24, 273), (x + 461, 273)), PANEL_BORDER, 1)
    for index, channel in enumerate(("Fp1", "C3", "O1")):
        y = 326 + index * 58
        canvas.text((x + 22, y - 5), channel, 10, MUTED, mono=True)
        canvas.line(((x + 62, y), (x + 459, y)), GRID, 0.8)
    for second in range(9):
        px = x + 62 + second / 8 * 397
        canvas.line(((px, 293), (px, 451)), GRID, 0.6)
        canvas.text((px, 470), f"{second}s", 9, MUTED, mono=True, anchor="mm")


def trace_points(x, channel, max_t=8.0):
    points = []
    count = 390
    for index in range(count + 1):
        t = max_t * index / count
        px = x + 62 + t / 8 * 397
        py = 326 + channel * 58 - signal(t, channel)
        points.append((px, py))
    return points


def draw_raw_trace(canvas, x, scan_t):
    for channel in range(3):
        points = trace_points(x, channel)
        canvas.line(points, mix(PANEL_BORDER, CYAN, 0.78), 1.35)
    scan_x = x + 62 + scan_t / 8 * 397
    canvas.line(((scan_x, 290), (scan_x, 452)), mix(GRID, CYAN, 0.60), 1)
    canvas.ellipse((scan_x - 3, 286, scan_x + 3, 292), CYAN)


def draw_artifact_map(canvas, x, scan_t, frame):
    plot_x = x + 62
    for event in EVENTS:
        start_x = plot_x + event["start"] / 8 * 397
        end_x = plot_x + event["end"] / 8 * 397
        revealed = smoothstep(event["start"] - 0.10, event["start"] + 0.28, scan_t)
        active = max(0.0, 1.0 - abs(scan_t - (event["start"] + event["end"]) / 2) / 0.9)
        color = mix(PANEL, event["color"], 0.11 + 0.09 * active)
        if revealed > 0:
            overlay = Image.new("RGBA", canvas.image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rounded_rectangle(
                Canvas.coords((start_x, 287, end_x, 452)),
                radius=6 * SCALE,
                fill=event["color"] + (round((18 + 17 * active) * revealed),),
            )
            canvas.image.alpha_composite(overlay)
            canvas = Canvas(canvas.image)
            canvas.line(((start_x, 289), (start_x, 451)), mix(GRID, event["color"], 0.65 * revealed), 1)
            canvas.line(((end_x, 289), (end_x, 451)), mix(GRID, event["color"], 0.65 * revealed), 1)

    for channel in range(3):
        points = trace_points(x, channel)
        canvas.line(points, mix(PANEL_BORDER, CYAN, 0.80), 1.30)
        for event in EVENTS:
            if scan_t < event["start"]:
                continue
            visible_end = min(scan_t, event["end"])
            if visible_end <= event["start"]:
                continue
            segment = []
            for index in range(81):
                t = event["start"] + (visible_end - event["start"]) * index / 80
                segment.append((plot_x + t / 8 * 397, 326 + channel * 58 - signal(t, channel)))
            strength = 1.0 if (channel == 0 and event["name"] == "EYE") or (channel == 1 and event["name"] == "MUSCLE") or (channel == 2 and event["name"] == "FAULT") or event["name"] == "MOTION" else 0.42
            canvas.line(segment, mix(CYAN, event["color"], strength), 2.0)

    # Keep labels above the traces so large artifacts never obscure the text.
    for event in EVENTS:
        revealed = smoothstep(event["start"] - 0.10, event["start"] + 0.28, scan_t)
        if revealed <= 0:
            continue
        start_x = plot_x + event["start"] / 8 * 397
        end_x = plot_x + event["end"] / 8 * 397
        label_width = 48 if event["name"] == "EYE" else 68 if event["name"] in ("MUSCLE", "MOTION") else 52
        label_x = (start_x + end_x) / 2 - label_width / 2
        canvas.pill(label_x, 279, event["name"], mix(MUTED, event["color"], revealed), label_width)

    scan_x = plot_x + scan_t / 8 * 397
    canvas.line(((scan_x, 290), (scan_x, 452)), CYAN, 1.15)
    pulse = 2.8 + 1.2 * math.sin(frame * 0.5)
    canvas.ellipse((scan_x - pulse, 289 - pulse, scan_x + pulse, 289 + pulse), CYAN)


def render_frame(frame):
    image = STATIC_BACKGROUND.copy()
    canvas = Canvas(image)
    progress = frame / (FRAMES - 1)
    scan_t = progress * 8

    draw_logo(canvas)
    canvas.pill(871, 38, "CONCEPT / DESIGN", VIOLET, 183)
    canvas.text((40, 105), "Make EEG artifacts visible.", 34, TEXT, bold=True)
    canvas.text((41, 153), "From raw recordings to interpretable artifact labels for downstream preprocessing.", 15, MUTED)

    draw_card(canvas, 40, "Raw EEG", "01  /  INPUT", CYAN)
    draw_card(canvas, 575, "Artifact map", "02  /  LABELED VIEW", VIOLET)
    draw_raw_trace(canvas, 40, scan_t)
    draw_artifact_map(canvas, 575, scan_t, frame)

    connector_y = 348
    canvas.line(((535, connector_y), (565, connector_y)), mix(PANEL_BORDER, CYAN, 0.65), 1.5)
    canvas.polygon(((563, connector_y - 5), (571, connector_y), (563, connector_y + 5)), CYAN)
    pulse_x = 535 + (frame % 12) / 11 * 28
    canvas.ellipse((pulse_x - 2.5, connector_y - 2.5, pulse_x + 2.5, connector_y + 2.5), TEXT)

    legend = (("EYE", VIOLET), ("MUSCLE", ROSE), ("MOTION", AMBER), ("RECORDING FAULTS", ORANGE))
    widths = (66, 97, 92, 175)
    total = sum(widths) + 3 * 20
    cursor = (WIDTH - total) / 2
    for (label, color), width in zip(legend, widths):
        canvas.ellipse((cursor, 529, cursor + 7, 536), color)
        canvas.text((cursor + 14, 526), label, 10, MUTED, bold=True, mono=True)
        cursor += width + 20

    canvas.line(((40, 557), (1060, 557)), PANEL_BORDER, 1)
    canvas.text((550, 578), "SYNTHETIC SIGNALS  ·  CONCEPT VISUALIZATION  ·  NOT A BENCHMARK", 9, MUTED, mono=True, anchor="mm")
    return image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def main():
    frames = [render_frame(index) for index in range(FRAMES)]
    frames[-1].save(POSTER, optimize=True)
    # Build one shared palette from the final frame, which contains every color.
    # Weight the accents explicitly so the smooth background cannot consume all
    # 256 palette slots and wash out the event colors.
    palette_source = frames[-1].copy()
    palette_draw = ImageDraw.Draw(palette_source)
    accents = (CYAN, VIOLET, ROSE, AMBER, ORANGE, TEXT, MUTED)
    swatch_width = WIDTH // len(accents)
    for index, color in enumerate(accents):
        palette_draw.rectangle(
            (index * swatch_width, 0, (index + 1) * swatch_width, 120), fill=color
        )
    palette = palette_source.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(
        OUTPUT,
        save_all=True,
        append_images=quantized[1:],
        duration=[FRAME_DURATION_MS] * (FRAMES - 1) + [900],
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.2f} MiB)")
    print(f"Wrote {POSTER}")


if __name__ == "__main__":
    main()
