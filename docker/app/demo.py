"""Build the demo data baked into the image: `python demo.py OUTPUT_FOLDER`.

The video is a fixed camera over a two-lane road. Nine vehicles pass, five in the near lane and
four in the far lane. One passes while the lens is out of focus and one while the picture is
black, so the default rules keep seven. A region over one lane keeps only that lane's traffic.
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import av
from PIL import Image, ImageDraw, ImageFilter

from quickstart import example_sessions   # examples/quickstart.py, copied in by the Dockerfile

WIDTH, HEIGHT, FPS, SECONDS = 960, 540, 24, 40
BLURRED, BLACK = (17.0, 21.0), (29.0, 32.5)
NEAR, FAR = 440, 318      # road height, in pixels, of each lane's wheels
VEHICLES = [              # start second, lane, colour, length
    (1.0, NEAR, "#b23a2e", 190), (5.5, FAR, "#e8e6df", 130), (9.0, NEAR, "#2f5f94", 320),
    (13.5, FAR, "#3d7a57", 130), (17.5, NEAR, "#d9a02b", 190), (22.0, FAR, "#8b3f5e", 220),
    (25.5, NEAR, "#f0eee8", 190), (29.5, FAR, "#55606e", 130), (34.0, NEAR, "#4a4f9a", 320)]


def road() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#b9c7cf")
    draw = ImageDraw.Draw(image)
    for i, top in enumerate((96, 60, 128, 84, 40, 112, 72, 100)):
        left = i * 124 - 16
        draw.rectangle([left, top, left + 112, 246], fill=("#7d8790", "#8b8378", "#717d83")[i % 3])
        for y in range(top + 14, 226, 26):
            for x in range(left + 12, left + 100, 24):
                draw.rectangle([x, y, x + 12, y + 14], fill="#c9d4d8" if (x + y) % 5 else "#eed9a0")
    draw.rectangle([0, 240, WIDTH, 262], fill="#8f9a72")
    draw.rectangle([0, 262, WIDTH, 480], fill="#50545a")
    draw.rectangle([0, 480, WIDTH, HEIGHT], fill="#9aa07c")
    draw.rectangle([0, 268, WIDTH, 271], fill="#e6e6e2")
    draw.rectangle([0, 470, WIDTH, 475], fill="#e6e6e2")
    for x in range(10, WIDTH, 96):
        draw.rectangle([x, 350, x + 52, 354], fill="#e6e6e2")
    return image


def add_vehicle(draw, x: float, wheels: int, colour: str, length: int) -> None:
    near = wheels == NEAR
    body, radius = (46, 17) if near else (32, 12)
    high = length > 200
    top = wheels - radius - (body * 2 if high else body)
    draw.rounded_rectangle([x, top, x + length, wheels - radius // 2], 8, fill=colour)
    if high:
        cab = x + length - 58 if near else x + 8
        draw.rectangle([cab, top + 10, cab + 48, top + 38], fill="#22303a")
    else:
        roof = top - body * 0.7
        draw.polygon([(x + length * .18, top + 2), (x + length * .3, roof),
                      (x + length * .7, roof), (x + length * .84, top + 2)], fill=colour)
        draw.polygon([(x + length * .24, top), (x + length * .33, roof + 5),
                      (x + length * .67, roof + 5), (x + length * .77, top)], fill="#22303a")
    for wheel in (x + length * .2, x + length * .8):
        draw.ellipse([wheel - radius, wheels - 2 * radius, wheel + radius, wheels], fill="#16181a")
        draw.ellipse([wheel - radius / 2, wheels - 1.5 * radius, wheel + radius / 2,
                      wheels - radius / 2], fill="#a9adb0")


def frames():
    empty = road()
    for i in range(FPS * SECONDS):
        t = i / FPS
        if BLACK[0] <= t < BLACK[1]:
            yield Image.new("RGB", (WIDTH, HEIGHT))
            continue
        image = empty.copy()
        for start, lane, colour, length in VEHICLES:
            travelled = (t - start) / 2.4 * (WIDTH + length)      # 2.4 seconds to cross
            if 0 <= travelled <= WIDTH + length:
                x = travelled - length if lane == NEAR else WIDTH - travelled
                add_vehicle(ImageDraw.Draw(image), x, lane, colour, length)
        blurred = BLURRED[0] <= t < BLURRED[1]
        yield image.filter(ImageFilter.GaussianBlur(14)) if blurred else image


def main(folder: Path) -> None:
    sessions = folder / "sensor sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    for name, rows in example_sessions().items():
        with open(sessions / f"{name}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with av.open(str(folder / "road camera.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for image in frames():
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
