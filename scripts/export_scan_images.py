"""Save every practice scan (train and validation) as a PNG, for looking at the data.

    .\\py.cmd scripts\\export_scan_images.py

One PNG per scan in scan_images/<split>/<class>/: trace on the left, retrace on the right,
each line levelled by its median, shown at half resolution (512 x 512). The blue ticks in
the margins mark the true onset line from the label. Also writes one overview sheet per
split and class (scan_images/overview_<split>_<class>.png, trace only).

Validation scans also show how our detector (CombinedDetector) did: a coloured frame and a
second header line with the outcome, and violet ticks at our alarm line. Outcomes come from
the per-line outputs saved by evaluate.py (results/runs/combined_val.npz) and the official
threshold in results/metrics.json. Extra outputs: scan_images/overview_val_detection.png
(all validation scans grouped by outcome) and scan_images/VALIDATION_DETECTION.md.
Viewing aid only: nothing here is used by the detector.
"""

import json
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
ALARM = (106, 76, 226)        # violet: our alarm line
THUMB, COLUMNS = 160, 6
FAST = 10                     # caught within this many lines after the onset = detected
OUTCOMES = {                  # key: (heading, frame colour)
    "detected": ("detected (alarm within 10 lines)", (0, 184, 148)),
    "late": ("hard: caught late (more than 10 lines)", (244, 114, 48)),
    "missed": ("hard: missed (no alarm)", (236, 70, 71)),
    "early": ("hard: alarm before the onset", (236, 70, 71)),
    "silent": ("clean scan, correctly no alarm", (160, 160, 160)),
    "false_alarm": ("clean scan, false alarm", (236, 70, 71)),
}


def detection_outcomes():
    """Outcome of our detector on every validation scan, from the saved evaluation run."""
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["val_official_tau"]["tau"]
    runs = np.load(paths.RESULTS / "runs" / "combined_val.npz")
    out = {}
    for scan_id, p_deg, probs in zip(runs["scan_id"], runs["p_deg"], runs["final_class_probs"]):
        hits = np.flatnonzero(p_deg >= tau)
        alarm = int(hits[0]) if hits.size else -1
        predicted = 1 + int(np.argmax(probs[1:])) if hits.size else 0
        out[str(scan_id)] = {"alarm": alarm, "predicted": predicted}
    return out


def classify(entry, result):
    onset, alarm = entry["label"]["onset_line"], result["alarm"]
    if onset < 0:
        return "silent" if alarm < 0 else "false_alarm"
    if alarm < 0:
        return "missed"
    if alarm < onset:
        return "early"
    return "detected" if alarm - onset <= FAST else "late"


def outcome_text(entry, result):
    onset, alarm = entry["label"]["onset_line"], result["alarm"]
    kind = classify(entry, result)
    text = {"detected": f"DETECTED: alarm at line {alarm}, {alarm - onset} line(s) after the onset",
            "late": f"HARD, caught late: alarm at line {alarm}, {alarm - onset} lines after the onset",
            "missed": "HARD, missed: no alarm",
            "early": f"HARD, alarm too early: line {alarm}, {onset - alarm} lines before the onset",
            "silent": "clean scan: correctly no alarm",
            "false_alarm": f"FALSE ALARM at line {alarm} on a clean scan"}[kind]
    if alarm >= 0:
        true_cls, predicted = entry["label"]["degradation_class"], result["predicted"]
        named = CLASS_NAMES[predicted].replace("_", " ")
        text += f"   ·   type named: {named}" + ("" if true_cls == 0 else (" (correct)" if predicted == true_cls else " (wrong)"))
    return kind, text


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
    result = entry.get("detection")
    head = HEAD + (18 if result else 0)
    width = 2 * MARGIN + 2 * SIZE + GAP
    sheet = Image.new("RGB", (width, head + SIZE + 6), "white")
    draw = ImageDraw.Draw(sheet)
    kind = None
    if result:
        kind, text = outcome_text(entry, result)
        colour = OUTCOMES[kind][1]
        draw.rectangle([0, 0, width - 1, head + SIZE + 5], outline=colour, width=5)
        draw.text((MARGIN, 25), text, fill=colour)
    sheet.paste(Image.fromarray(to_gray(trace, low, high)), (MARGIN, head))
    sheet.paste(Image.fromarray(to_gray(retrace, low, high)), (MARGIN + SIZE + GAP, head))
    where = f"onset at line {onset}" if onset >= 0 else "no damage"
    draw.text((MARGIN, 7), f"{entry['scan_id']}   {CLASS_NAMES[cls].replace('_', ' ')}   {where}   "
              f"{entry['pixel_size_nm']:g} nm per pixel   sample: {label.get('sample_category', '?')}   "
              f"left: trace, right: retrace", fill=(25, 25, 25))
    marks = [(onset, ONSET)] + ([(result["alarm"], ALARM)] if result and result["alarm"] >= 0 else [])
    for line, colour in marks:
        if line < 0:
            continue
        y = head + line // 2
        for x0 in (5, MARGIN + SIZE, width - MARGIN + 1):
            x1 = x0 + (GAP if x0 == MARGIN + SIZE else MARGIN - 6)
            draw.rectangle([x0, y - 1, x1 - 1, y + 1], fill=colour)
    target = folder(entry)
    target.mkdir(parents=True, exist_ok=True)
    sheet.save(target / f"{entry['scan_id']}.png", optimize=True)
    small = Image.fromarray(to_gray(trace, low, high)).resize((THUMB, THUMB), Image.LANCZOS)
    return entry["scan_id"], entry["split"], cls, onset, np.asarray(small), kind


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


def detection_overview(done, entries):
    """All validation scans grouped by how our detector did, plus a markdown table."""
    by_id = {e["scan_id"]: e for e in entries}
    cell = THUMB + 8
    groups = [(k, sorted(d for d in done if d[1] == "val" and d[5] == k)) for k in OUTCOMES]
    groups = [(k, items) for k, items in groups if items]
    height = 34 + sum(28 + -(-len(items) // COLUMNS) * (cell + 30) for _, items in groups)
    sheet = Image.new("RGB", (COLUMNS * cell + 8, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "Validation scans by how our detector did (trace only; blue tick = true onset, "
              "violet tick = our alarm)", fill=(25, 25, 25))
    y = 34
    for kind, items in groups:
        heading, colour = OUTCOMES[kind]
        draw.text((8, y + 6), f"{heading}: {len(items)} scans", fill=colour)
        y += 28
        for i, (scan_id, _, cls, onset, small, _) in enumerate(items):
            x, top = 8 + (i % COLUMNS) * cell, y + (i // COLUMNS) * (cell + 30)
            alarm = by_id[scan_id]["detection"]["alarm"]
            draw.text((x, top), f"{scan_id.replace('scan_', '')}  {CLASS_NAMES[cls].replace('_', ' ')}",
                      fill=(102, 102, 102))
            sheet.paste(Image.fromarray(small), (x, top + 14))
            draw.rectangle([x - 1, top + 13, x + THUMB, top + 14 + THUMB], outline=colour, width=2)
            for line, mark in ((onset, ONSET), (alarm, ALARM)):
                if line >= 0:
                    yy = top + 14 + round(line * THUMB / 1024)
                    draw.rectangle([x - 7, yy - 1, x - 2, yy + 1], fill=mark)
            if onset >= 0 and alarm >= 0:
                draw.text((x, top + 16 + THUMB), f"onset {onset}, alarm {alarm}", fill=(102, 102, 102))
            elif onset >= 0:
                draw.text((x, top + 16 + THUMB), f"onset {onset}, no alarm", fill=(102, 102, 102))
            elif alarm >= 0:
                draw.text((x, top + 16 + THUMB), f"alarm {alarm}", fill=(102, 102, 102))
        y += -(-len(items) // COLUMNS) * (cell + 30)
    sheet.save(OUT / "overview_val_detection.png", optimize=True)

    lines = ["# How our detector did on each validation scan", "",
             "From the saved evaluation run (`results/runs/combined_val.npz`, official threshold). "
             f"\"Detected\" means the alarm came at most {FAST} lines after the true onset.", "",
             "| Outcome | Scans |", "| --- | ---: |"]
    lines += [f"| {OUTCOMES[k][0]} | {len(items)} |" for k, items in groups]
    lines += ["", "| Scan | True type | px (nm) | Sample | True onset | Our alarm | Delay | Outcome | Type named |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |"]
    for kind, items in groups:
        for scan_id, *_ in items:
            e = by_id[scan_id]; r = e["detection"]; label = e["label"]
            onset, alarm = label["onset_line"], r["alarm"]
            delay = str(alarm - onset) if onset >= 0 and alarm >= 0 else "-"
            named = CLASS_NAMES[r["predicted"]].replace("_", " ") if alarm >= 0 else "-"
            lines.append(f"| {scan_id} | {CLASS_NAMES[label['degradation_class']].replace('_', ' ')} | "
                         f"{e['pixel_size_nm']:g} | {label.get('sample_category', '?')} | "
                         f"{onset if onset >= 0 else '-'} | {alarm if alarm >= 0 else '-'} | {delay} | "
                         f"{OUTCOMES[kind][0]} | {named} |")
    (OUT / "VALIDATION_DETECTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    entries = [e for split in ("train", "val") for e in load_manifest(split)]
    detection = detection_outcomes()
    for entry in entries:
        if entry["split"] == "val":
            entry["detection"] = detection[entry["scan_id"]]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(export, entries))
    for split in ("train", "val"):
        for cls in range(len(CLASS_NAMES)):
            items = sorted((s, o, t) for s, sp, c, o, t, _ in done if sp == split and c == cls)
            overview(split, cls, items)
    detection_overview(done, entries)
    print(f"saved {len(done)} scans, 11 overview sheets and VALIDATION_DETECTION.md to {OUT}")


if __name__ == "__main__":
    main()
