"""Save every practice scan (train and validation) as a PNG, for looking at the data.

    .\\py.cmd scripts\\export_scan_images.py

One PNG per scan in scan_images/<split>/<class>/: trace on the left, retrace on the right,
each line levelled by its median, shown at half resolution (512 x 512). The blue ticks in
the margins mark the true onset line from the label. Also writes one overview sheet per
split and class (scan_images/overview_<split>_<class>.png, trace only).
Viewing aid only: nothing here is used by the detector.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.io import CLASS_NAMES, load_manifest, load_scan

OUT = paths.REPO / "scan_images"
SIZE, MARGIN, GAP, HEAD = 512, 14, 8, 26
ONSET = (37, 125, 224)        # blue, as in the other figures
THUMB, COLUMNS = 160, 6


def to_gray(image, low, high):
    return np.clip(255.0 * (image - low) / max(high - low, 1e-6), 0, 255).astype(np.uint8)


def halve(image):
    n, m = image.shape
    return image.reshape(n // 2, 2, m // 2, 2).mean(axis=(1, 3))


def folder(entry):
    cls = entry["label"]["degradation_class"]
    return OUT / entry["split"] / f"{cls}_{CLASS_NAMES[cls]}"


def export(entry):
    trace, retrace = load_scan(entry)
    trace = halve(trace - np.median(trace, axis=1, keepdims=True))
    retrace = halve(retrace - np.median(retrace, axis=1, keepdims=True))
    low, high = np.percentile(np.concatenate([trace, retrace]), [1, 99.5])
    label = entry["label"]
    cls, onset = label["degradation_class"], label["onset_line"]
    width = 2 * MARGIN + 2 * SIZE + GAP
    sheet = Image.new("RGB", (width, HEAD + SIZE + 6), "white")
    sheet.paste(Image.fromarray(to_gray(trace, low, high)), (MARGIN, HEAD))
    sheet.paste(Image.fromarray(to_gray(retrace, low, high)), (MARGIN + SIZE + GAP, HEAD))
    draw = ImageDraw.Draw(sheet)
    where = f"onset at line {onset}" if onset >= 0 else "no damage"
    draw.text((MARGIN, 7), f"{entry['scan_id']}   {CLASS_NAMES[cls].replace('_', ' ')}   {where}   "
              f"{entry['pixel_size_nm']:g} nm per pixel   sample: {label.get('sample_category', '?')}   "
              f"left: trace, right: retrace", fill=(25, 25, 25))
    if onset >= 0:
        y = HEAD + onset // 2
        for x0 in (0, MARGIN + SIZE, width - MARGIN + 2):
            x1 = x0 + (GAP if x0 == MARGIN + SIZE else MARGIN - 2)
            draw.rectangle([x0, y - 1, x1 - 1, y + 1], fill=ONSET)
    target = folder(entry)
    target.mkdir(parents=True, exist_ok=True)
    sheet.save(target / f"{entry['scan_id']}.png", optimize=True)
    small = Image.fromarray(to_gray(trace, low, high)).resize((THUMB, THUMB), Image.LANCZOS)
    return entry["scan_id"], entry["split"], cls, onset, np.asarray(small)


def overview(split, cls, items):
    rows = -(-len(items) // COLUMNS)
    cell = THUMB + 8
    sheet = Image.new("RGB", (COLUMNS * cell + 8, 30 + rows * (cell + 16)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), f"{split}: {CLASS_NAMES[cls].replace('_', ' ')} ({len(items)} scans, trace only, "
              f"blue tick = true onset)", fill=(25, 25, 25))
    for i, (scan_id, onset, small) in enumerate(items):
        x, y = 8 + (i % COLUMNS) * cell, 30 + (i // COLUMNS) * (cell + 16)
        sheet.paste(Image.fromarray(small), (x, y + 14))
        draw.text((x, y), scan_id.replace("scan_", ""), fill=(102, 102, 102))
        if onset >= 0:
            line = y + 14 + round(onset * THUMB / 1024)
            draw.rectangle([x - 6, line - 1, x - 1, line + 1], fill=ONSET)
    sheet.save(OUT / f"overview_{split}_{cls}_{CLASS_NAMES[cls]}.png", optimize=True)


def main():
    entries = [e for split in ("train", "val") for e in load_manifest(split)]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(export, entries))
    for split in ("train", "val"):
        for cls in range(len(CLASS_NAMES)):
            items = sorted((s, o, t) for s, sp, c, o, t in done if sp == split and c == cls)
            overview(split, cls, items)
    print(f"saved {len(done)} scans and 10 overview sheets to {OUT}")


if __name__ == "__main__":
    main()
