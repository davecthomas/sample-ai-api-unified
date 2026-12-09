"""Regenerate the bundled sample images in assets/ using Pillow.

The images are deliberately simple, unambiguous shapes so vision-model
descriptions are easy to eyeball for correctness.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
SIZE = 512
# The Classification screen's pictures: smaller, so describing one costs fewer
# image tokens. Each shows one fact a vision model can read off plainly.
CLASSIFY_DIR = ASSETS_DIR / "classify"
SMALL = 384

# Bar heights, left to right, as a share of the plot height.
CHART_SERIES: dict[str, tuple[int, ...]] = {
    "chart_rising": (20, 32, 41, 55, 68, 82),
    "chart_falling": (85, 71, 60, 44, 30, 18),
    "chart_flat": (50, 52, 49, 51, 50, 48),
    "chart_volatile": (30, 78, 22, 90, 35, 70),
}

# Which lamp is lit: 0 red, 1 amber, 2 green, None for a dark signal.
TRAFFIC_LIGHTS: dict[str, int | None] = {
    "light_red": 0,
    "light_amber": 1,
    "light_green": 2,
    "light_dark": None,
}

# Fuel left, as a share of a full tank.
FUEL_GAUGES: dict[str, float] = {
    "gauge_low": 0.08,
    "gauge_half": 0.52,
    "gauge_full": 0.95,
}


def red_circle_blue_square() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 156, 240, 356), fill="#d62828", outline="#7a1010", width=6)
    draw.rectangle((280, 156, 480, 356), fill="#1d4ed8", outline="#0b2a80", width=6)
    return image


def sunset_mountains() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    for y in range(SIZE):
        blend = y / SIZE
        draw.line(
            [(0, y), (SIZE, y)],
            fill=(int(255 - 60 * blend), int(140 + 40 * blend), int(60 + 30 * blend)),
        )
    draw.ellipse((196, 120, 316, 240), fill="#ffd166")
    draw.polygon([(0, 512), (150, 260), (300, 512)], fill="#4a3f6b")
    draw.polygon([(180, 512), (360, 220), (512, 512)], fill="#372f52")
    return image


def green_triangle_yellow_star() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), "#111827")
    draw = ImageDraw.Draw(image)
    draw.polygon([(128, 400), (256, 128), (384, 400)], fill="#22c55e", outline="#14532d")
    star = [
        (410, 60),
        (424, 104),
        (470, 104),
        (433, 131),
        (447, 175),
        (410, 148),
        (373, 175),
        (387, 131),
        (350, 104),
        (396, 104),
    ]
    draw.polygon(star, fill="#facc15")
    return image


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1 has one fixed-size default font
        return ImageFont.load_default()


def bar_chart(heights: tuple[int, ...]) -> Image.Image:
    image = Image.new("RGB", (SMALL, SMALL), "white")
    draw = ImageDraw.Draw(image)
    left, bottom, top, right = 48, 330, 40, 360
    draw.line([(left, top), (left, bottom), (right, bottom)], fill="#111827", width=3)
    width = (right - left) // len(heights)
    font = _font(16)
    for index, height in enumerate(heights):
        x0 = left + index * width + 8
        y0 = bottom - int((bottom - top) * height / 100)
        draw.rectangle((x0, y0, x0 + width - 16, bottom - 2), fill="#2563eb")
        draw.text((x0 + 4, bottom + 10), f"Q{index + 1}", fill="#111827", font=font)
    return image


def traffic_light(lit: int | None) -> Image.Image:
    image = Image.new("RGB", (SMALL, SMALL), "#dbeafe")
    draw = ImageDraw.Draw(image)
    draw.rectangle((182, 300, 202, SMALL), fill="#374151")
    draw.rounded_rectangle((132, 24, 252, 304), radius=24, fill="#1f2937")
    bright = ("#ef4444", "#f59e0b", "#22c55e")
    for index, colour in enumerate(bright):
        y0 = 40 + index * 88
        fill = colour if index == lit else "#4b5563"
        draw.ellipse((152, y0, 232, y0 + 80), fill=fill)
    return image


def fuel_gauge(level: float) -> Image.Image:
    import math

    image = Image.new("RGB", (SMALL, SMALL), "#f8fafc")
    draw = ImageDraw.Draw(image)
    cx, cy, radius = SMALL // 2, 250, 150
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    draw.arc(box, start=180, end=360, fill="#111827", width=10)
    for step in range(5):
        angle = math.pi * (1 - step / 4)
        inner, outer = radius - 26, radius - 6
        draw.line(
            [
                (cx + inner * math.cos(angle), cy - inner * math.sin(angle)),
                (cx + outer * math.cos(angle), cy - outer * math.sin(angle)),
            ],
            fill="#111827",
            width=5,
        )
    font = _font(36)
    draw.text((cx - radius - 8, cy + 14), "E", fill="#b91c1c", font=font)
    draw.text((cx + radius - 16, cy + 14), "F", fill="#111827", font=font)
    angle = math.pi * (1 - level)
    tip = (cx + (radius - 30) * math.cos(angle), cy - (radius - 30) * math.sin(angle))
    draw.line([(cx, cy), tip], fill="#dc2626", width=8)
    draw.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill="#111827")
    return image


def main() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)
    for name, build in (
        ("red_circle_blue_square", red_circle_blue_square),
        ("sunset_mountains", sunset_mountains),
        ("green_triangle_yellow_star", green_triangle_yellow_star),
    ):
        path = ASSETS_DIR / f"{name}.png"
        build().save(path)
        print(f"wrote {path}")
    CLASSIFY_DIR.mkdir(exist_ok=True)
    pictures: dict[str, Image.Image] = {}
    pictures.update({name: bar_chart(h) for name, h in CHART_SERIES.items()})
    pictures.update({name: traffic_light(lit) for name, lit in TRAFFIC_LIGHTS.items()})
    pictures.update({name: fuel_gauge(level) for name, level in FUEL_GAUGES.items()})
    for name, picture in pictures.items():
        path = CLASSIFY_DIR / f"{name}.png"
        picture.save(path, optimize=True)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
