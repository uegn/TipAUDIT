"""Interactive page for the blind test: all 50 blinded scans, each replayable line by line.

    .\\py.cmd scripts\\make_blind_page.py --blind <blind folder>      # the folder with manifest.json and the .afmr scans

Every scan is streamed through CombinedDetector exactly as in scripts/make_submission.py
(organizers' gated streamer, fixed tau). Per line we keep what the live demo draws: the
trace (row median removed, shrunk to 512 x 512 for display), the two evidences and the
damage-type probabilities. The alarm line and the named type are checked against
predictions.csv, so the page shows the submitted file and nothing else.
The page is one self-contained HTML file (no network requests): scripts/blind_page_template.html
with the data put in. The streamed data are cached in data/blind_page_cache.npz; delete that
file, or pass --fresh, to stream again.
Writes docs/index.html.
"""

import argparse
import base64
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_submission import DETECTOR, TAU
from tipdet import paths
from tipdet.detectors import CombinedDetector
from tipdet.io import CLASS_NAMES
from evaluation.row_container import open_rows  # organizers' streamer

SIDE = 512                 # displayed image size in pixels
FLOOR = -6.0               # the evidence axis is clipped here, as in the live demo
TEMPLATE = Path(__file__).with_name("blind_page_template.html")
CACHE = paths.REPO / "data" / "blind_page_cache.npz"


def stream_scan(path, entry):
    """One blinded scan through the detector, line by line. Returns what the page draws."""
    n, m = entry["n_lines"], entry["n_columns"]
    image = np.empty((n, m), dtype=np.float32)
    p_deg = np.empty(n)
    probs = np.empty((n, len(CLASS_NAMES)))
    seconds = 0.0
    with open_rows(path, entry, master=None) as rows:
        detector = CombinedDetector(dict(rows.info))
        for _ in range(n):
            y, trace, retrace = rows.next_line()
            started = time.perf_counter()
            answer = detector.step(y, trace, retrace)
            seconds += time.perf_counter() - started
            image[y] = np.asarray(trace) - np.median(trace)
            p_deg[y], probs[y] = rows.submit(y, answer)        # unlocks the next line
    hits = np.flatnonzero(p_deg >= TAU)                        # same rule as blind_submit.py
    alarm = int(hits[0]) if hits.size else -1
    low, high = np.percentile(image, [1, 99.5])
    shown = image.reshape(SIDE, n // SIDE, SIDE, m // SIDE).mean(axis=(1, 3))
    shown = np.clip((shown - low) / max(high - low, 1e-6), 0, 1)
    types = np.zeros((n, 4))
    if alarm >= 0:
        damaged = probs[alarm:, 1:]
        types[alarm:] = damaged / damaged.sum(axis=1, keepdims=True)
    return {"image": np.round(255 * shown).astype(np.uint8),
            "evidence": np.clip(np.array(detector.explain), FLOOR, 300.0),
            "types": types, "alarm": alarm, "start": int(detector.start),
            "fired_by": detector.fired_by[0] if alarm >= 0 and detector.fired_by else "",
            "predicted": int(1 + np.argmax(probs[-1, 1:])) if alarm >= 0 else 0,
            "ms_per_line": 1000 * seconds / n}


def stream_all(blind, entries):
    keys = ("image", "evidence", "types", "alarm", "start", "fired_by", "predicted", "ms_per_line")
    runs = {k: [] for k in keys}
    for i, entry in enumerate(entries):
        run = stream_scan(blind / entry["file"], entry)
        for k in keys:
            runs[k].append(run[k])
        print(f"{i + 1:2d}/{len(entries)} {entry['scan_id']}  alarm {run['alarm']:4d}  "
              f"{CLASS_NAMES[run['predicted']]}", flush=True)
    return {k: np.array(v) for k, v in runs.items()}


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def webp(image):
    buffer = io.BytesIO()
    Image.fromarray(image, mode="L").save(buffer, format="WEBP", quality=88, method=6)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blind", required=True, help="folder with the blinded manifest.json and .afmr scans")
    parser.add_argument("--predictions", default=str(paths.REPO / "predictions.csv"))
    parser.add_argument("--out", default=str(paths.REPO / "docs" / "index.html"))
    parser.add_argument("--fresh", action="store_true", help="stream the scans again even if a cache exists")
    args = parser.parse_args()
    blind = Path(args.blind)
    entries = json.loads((blind / "manifest.json").read_text(encoding="utf-8"))
    ids = [e["scan_id"] for e in entries]

    if CACHE.exists() and not args.fresh and list(np.load(CACHE)["ids"]) == ids:
        runs = dict(np.load(CACHE))
        print("using", CACHE)
    else:
        runs = stream_all(blind, entries)
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, ids=np.array(ids), **runs)

    # The page must show the submitted file: same alarm line and same named type.
    with open(args.predictions, encoding="utf-8", newline="") as handle:
        submitted = {row["scan_id"]: row for row in csv.DictReader(handle)}
    for i, scan_id in enumerate(ids):
        row = submitted[scan_id]
        ours = (int(runs["alarm"][i]), int(runs["predicted"][i]))
        if ours != (int(row["onset_line"]), int(row["predicted_class"])):
            raise SystemExit(f"{scan_id}: this run gives {ours}, predictions.csv has "
                             f"({row['onset_line']}, {row['predicted_class']})")

    scans = []
    for i, entry in enumerate(entries):
        alarm = int(runs["alarm"][i])
        scans.append({
            "id": entry["scan_id"], "pixel": entry["pixel_size_nm"], "lines": entry["n_lines"],
            "alarm": alarm, "start": int(runs["start"][i]), "firedBy": str(runs["fired_by"][i]),
            "predicted": int(runs["predicted"][i]),
            "confidence": float(runs["types"][i][-1].max()) if alarm >= 0 else None,
            "pDegMax": float(submitted[entry["scan_id"]]["p_deg_max"]),
            "image": webp(runs["image"][i]),
            "evidence": b64(np.round(100 * runs["evidence"][i]).astype("<i2")),     # (lines, 2): spike, network
            "types": b64(np.round(255 * runs["types"][i]).astype(np.uint8)),        # (lines, 4)
        })
    data = {"tau": TAU, "floor": FLOOR, "detector": DETECTOR, "side": SIDE,
            "classNames": [name.replace("_", " ").capitalize() for name in CLASS_NAMES],
            "msPerLine": float(np.mean(runs["ms_per_line"])), "scans": scans}
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB), {len(scans)} scans, "
          f"{float(np.mean(runs['ms_per_line'])):.1f} ms per line")


if __name__ == "__main__":
    main()
