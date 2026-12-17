"""README figure: the validation scans our detector catches late or gets wrong, grouped by cause.

    .\\py.cmd scripts\\make_limits_figure.py          # light page
    .\\py.cmd scripts\\make_limits_figure.py dark     # for GitHub's dark theme (..._dark.png)

Left column: the outcome on all 50 validation scans, the median delay per damage type, and
every gradual-blunting scan from onset to alarm. Right: one tile for each of the 18 scans that
are not "correct" in results_validation.gif (10 caught more than 10 lines late, 6 missed,
1 alarm before the onset, 1 false alarm on a clean scan), with the true onset and our alarm
drawn on the image.
Alarms come from the saved evaluation run (results/runs/combined_val.npz, written by
evaluate.py) with the official threshold in results/metrics.json. Onset, the first line where
the change is measurable and the largest image change come from the organizers' labels. The
grouping by cause and the texts are ours (notes/PHASE3_DETECTOR.md) and are written for this
validation set: the script stops if the scans or their outcomes no longer match.
Same drawing toolkit, fonts and colours as scripts/make_phase_gifs.py.
Writes results/figures/limits_validation[_dark].png (1400 x 850, saved at twice that).
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_phase_gifs as film
from make_phase_gifs import BG, DARK, DOWN, GRID, INK, MUTED, RULE, UP
from tipdet import paths
from tipdet.io import load_manifest, load_scan

W, HEIGHT, SCALE = 1400, 850, 2            # drawn in these units, saved SCALE times as large
LEFT, INDENT, SPLIT, RIGHT = 40, 60, 436, 462      # left column, its indented part, the divider, the tiles
TILE, GAP = 104, 10
FAST = 10                                    # an alarm at most this many lines after the onset is "correct"
# Outcome colours as in results_validation.gif; line colours as in the live demo GIFs.
GOOD, LATE, BAD = ("#648fff", "#a6c8ff", "#dc267f") if DARK else ("#2e9e44", "#b5d334", "#c0242c")
ONSET, ALARM = ("#ffb000", "#dc267f") if DARK else ("#257de0", "#ec4647")
QUIET, FOCUS = DOWN, UP                      # clean scans and the other damage types; gradual blunting

# The groups, with the scans in the order they are drawn. "detail" picks the last caption line.
GROUPS = [
    {"title": "Gradual blunting: caught, but late", "detail": None,
     "note": ["The image drifts instead of jumping. In 7 of these 8 scans the change is first measurable "
              "14–70 lines after the onset."],
     "scans": ["033", "004", "044", "010", "039", "006", "014", "041"]},
    {"title": "Small changes at 5 nm per pixel", "detail": "change",
     "note": ["On thin fibers and DNA strands the damaged tip changes the", "image by at most 1.9–2.7 nm (value "
              "under each tile)."],
     "scans": ["012", "028", "047", "000"]},
    {"title": "Double tip with little to see", "detail": "ghost",
     "note": ["The ghost copy changes the image by only", "0.3–5.1 nm. All three are missed."],
     "scans": ["011", "036", "026"]},
    {"title": "The scene itself misleads", "detail": "kind",
     "note": ["Large smooth bacteria hide a real change or look", "like one; a flat-topped shape sets off an early "
              "alarm."],
     "scans": ["027", "001", "003"]},
]
KIND = {0: "clean scan", 1: "gradual blunting", 2: "abrupt fracture", 3: "double tip", 4: "debris pickup"}
SHORT = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}


def outcomes():
    """Per validation scan: label facts, our alarm line and the outcome (good, late or bad)."""
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["val_official_tau"]["tau"]
    runs = np.load(paths.RESULTS / "runs" / "combined_val.npz")
    alarm = {}
    for scan_id, p_deg in zip(runs["scan_id"], runs["p_deg"]):
        hits = np.flatnonzero(p_deg >= tau)
        alarm[str(scan_id)] = int(hits[0]) if hits.size else -1
    scans = {}
    for entry in load_manifest("val"):
        label, a = entry["label"], alarm[entry["scan_id"]]
        kind, onset = label["degradation_class"], label["onset_line"]
        if kind == 0:
            result, text = ("good", "No alarm") if a < 0 else ("bad", "False alarm")
        elif a < 0:
            result, text = "bad", "Missed"
        elif a < onset:
            result, text = "bad", "Too early"
        else:
            result, text = ("good" if a - onset <= FAST else "late"), f"+{a - onset} lines"
        visible = label["first_observable_line"]
        scans[entry["scan_id"][-3:]] = {
            "entry": entry, "kind": kind, "onset": onset, "alarm": a, "result": result, "text": text,
            "lines": entry["n_lines"], "measurable": visible - onset if visible >= 0 else None,
            "change": label["max_abs_D_nm"],
            # official scoring: a miss or an early alarm counts as the lines left in the scan
            "delay": None if kind == 0 else (a - onset if a >= onset else entry["n_lines"] - onset)}
    return scans


def check(scans):
    """The texts in GROUPS are written for this validation run: stop if it no longer matches."""
    shown = [s for group in GROUPS for s in group["scans"]]
    wrong = sorted(s for s, scan in scans.items() if scan["result"] != "good")
    if sorted(shown) != wrong:
        raise SystemExit(f"GROUPS no longer lists the late or wrong scans: expected {wrong}")
    blunt = [scans[s] for s in GROUPS[0]["scans"]]
    small = [scans[s]["change"] for s in GROUPS[1]["scans"]]
    ghost = [scans[s]["change"] for s in GROUPS[2]["scans"]]
    facts = (all(s["kind"] == 1 for s in blunt), sum(s["result"] == "late" for s in blunt) == 7,
             sum(14 <= s["measurable"] <= 70 for s in blunt) == 7 and len(blunt) == 8,
             all(scans[s]["entry"]["pixel_size_nm"] == 5 for s in GROUPS[1]["scans"]),
             (round(min(small), 1), round(max(small), 1)) == (1.9, 2.7),
             (round(min(ghost), 1), round(max(ghost), 1)) == (0.3, 5.1),
             all(scans[s]["kind"] == 3 and scans[s]["alarm"] < 0 for s in GROUPS[2]["scans"]))
    if not all(facts):
        raise SystemExit(f"a statement in GROUPS no longer holds: {facts}")


def right_edge(st, artist):
    """Where a text ends, in drawing units (measured at the resolution the figure is saved at)."""
    return artist.get_window_extent(st.fig.canvas.get_renderer()).x1 / SCALE


def pair(st, x, y, lead, rest, size, rest_size=None, gap=8):
    """A bold lead-in and muted text after it, on one line."""
    first = st.text(x, y, lead, size, "bold")
    return first, st.text(right_edge(st, first) + gap, y, rest, rest_size or size, color=MUTED)


def thumbnail(entry, side):
    """Trace image, each line levelled by its median, as in the other figures."""
    trace, _ = load_scan(entry)
    trace = trace - np.median(trace, axis=1, keepdims=True)
    low, high = np.percentile(trace, [1, 99.5])
    gray = np.clip(255 * (trace - low) / max(high - low, 1e-6), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(gray).resize((side, side), Image.LANCZOS))


def mark(st, x, y, onset=True, width=TILE):
    """The onset (dashed) or alarm (solid) line across a tile, on a dark halo so it shows on any image."""
    st.line([x, x + width], [y, y], "#000000", 3.8, z=4, cap="butt").set_alpha(0.55)
    st.line([x, x + width], [y, y], ONSET if onset else ALARM, 2.0, z=5, dash=(6, 3.5) if onset else None, cap="butt")


def outcome_bars(st, scans):
    """How many of the 40 damaged and 10 clean scans end up where."""
    st.text(LEFT, 44, "Outcomes", 20, "bold")
    unit = (SPLIT - 26 - LEFT) / 40
    damaged = [s for s in scans.values() if s["kind"] > 0]
    clean = [s for s in scans.values() if s["kind"] == 0]
    early = sum(1 for s in damaged if 0 <= s["alarm"] < s["onset"])
    missed = sum(1 for s in damaged if s["alarm"] < 0)
    rows = ((80, f"{len(damaged)} damaged scans", [(sum(s["result"] == "good" for s in damaged), GOOD, "within 10 lines"),
                                                  (sum(s["result"] == "late" for s in damaged), LATE, "late"),
                                                  (missed, BAD, "missed"), (early, BAD, "too early")]),
            (156, f"{len(clean)} clean scans", [(sum(s["result"] == "good" for s in clean), QUIET, "no alarm"),
                                               (sum(s["result"] == "bad" for s in clean), BAD, "false alarm")]))
    for y, name, parts in rows:
        st.text(LEFT, y - 9, name, 14.5, color=MUTED)
        x = LEFT
        for count, colour, text in parts:
            st.rect(x, y, count * unit - 2, 20, fill=colour, z=3)          # 2 px of page between segments
            if text == "too early":                                         # one scan: label above the bar's end
                first, rest = pair(st, 0, y - 9, str(count), text, 14.5, gap=5)
                shift = x + count * unit - 2 - right_edge(st, rest)
                for artist in (first, rest):
                    artist.set_x(artist.get_position()[0] + shift)
            elif text == "false alarm":                                     # one scan: label beside the bar
                pair(st, x + count * unit + 8, y + 15, str(count), text, 14.5, gap=5)
            else:
                pair(st, x, y + 39, str(count), text, 14.5, gap=5)
            x += count * unit


def blunting(st, scans):
    """The focus of the figure: gradual blunting is the slow case, in summary and scan by scan."""
    st.rect(LEFT, 236, 5, HEIGHT - 236 - 34, fill=FOCUS, z=3)
    st.text(INDENT, 262, "Gradual blunting is caught last", 20, "bold")
    st.text(INDENT, 284, "Median alarm delay by damage type, in scan lines", 13.5, color=MUTED)
    st.text(INDENT, 302, "(a miss counts as the lines left in the scan)", 13.5, color=MUTED)
    medians = {k: float(np.median([s["delay"] for s in scans.values() if s["kind"] == k])) for k in range(1, 5)}
    scale = 170 / max(medians.values())
    for row, k in enumerate(sorted(medians, key=medians.get, reverse=True)):
        y = 320 + 25 * row
        worst = k == 1
        st.text(INDENT + 122, y + 13, KIND[k].capitalize(), 14.5, "bold" if worst else "regular",
                INK if worst else MUTED, ha="right")
        length = max(medians[k] * scale, 3)
        st.rect(INDENT + 132, y, length, 16, fill=FOCUS if worst else QUIET, z=3)
        st.text(INDENT + 132 + length + 8, y + 13, f"{medians[k]:g}", 14.5, "bold", INK if worst else MUTED)

    st.text(INDENT, 456, "Every blunting scan, from onset to alarm", 17, "bold")
    st.line([INDENT + 6, INDENT + 6], [469, 485], MUTED, 1.4, z=4, dash=(3, 3), cap="butt")
    st.text(INDENT + 16, 482, "10-line target", 13, color=MUTED)
    st.line([INDENT + 122, INDENT + 122], [469, 485], INK, 2.4, z=4, cap="butt")
    st.text(INDENT + 132, 482, "change first measurable (0.3 nm)", 13, color=MUTED)
    rows = sorted((s for s in scans.values() if s["kind"] == 1), key=lambda s: (s["alarm"] < 0, s["delay"]))
    x0, top, pitch = INDENT + 62, 500, 24
    scale = (SPLIT - 30 - x0) / 480.0
    bottom = top + pitch * len(rows)
    for tick in range(0, 500, 100):
        st.line([x0 + tick * scale] * 2, [top - 4, bottom], GRID, 1.2, z=1, cap="butt")
        st.text(x0 + tick * scale, bottom + 18, str(tick), 13, color=MUTED, ha="center")
    st.line([x0 + FAST * scale] * 2, [top - 4, bottom], MUTED, 1.4, z=4, dash=(3, 3), cap="butt")
    st.text(x0, bottom + 38, "scan lines after the true onset", 13, color=MUTED)
    for row, scan in enumerate(rows):
        y = top + pitch * row
        length = scan["delay"] * scale
        st.text(x0 - 8, y + 14, scan["entry"]["scan_id"].replace("scan_", ""), 13.5, color=MUTED, ha="right")
        if scan["alarm"] < 0:                       # no alarm: an open bar to the end of the scan
            st.rect(x0, y + 2, length, 15, fill=BG, edge=BAD, width=2, z=3)
            st.text(x0 + length - 8, y + 14, "missed: scan ended", 13, "bold", ha="right")
        else:
            st.rect(x0, y + 2, max(length, 2), 15, fill=GOOD if scan["result"] == "good" else LATE, z=3)
            st.text(x0 + max(length, FAST * scale) + 7, y + 14, f"+{scan['delay']}", 13.5, "bold")
        at = x0 + scan["measurable"] * scale
        st.line([at, at], [y, y + 19], INK, 2.4, z=5, cap="butt")


def tiles(st, scans, group, number, x, y):
    """A numbered heading, a short explanation, and the group's tiles with their captions."""
    st.circle(x + 13, y + 21, 13, fill=INK)
    st.text(x + 13, y + 26.5, str(number), 15, "bold", BG, ha="center")
    pair(st, x + 36, y + 28, group["title"], f"{len(group['scans'])} scans", 19, rest_size=14, gap=10)
    for k, line in enumerate(group["note"]):
        st.text(x, y + 52 + 18 * k, line, 13.5, color=MUTED)
    top = y + 48 + 18 * len(group["note"])
    for k, name in enumerate(group["scans"]):
        scan, left = scans[name], x + k * (TILE + GAP)
        st.image(thumbnail(scan["entry"], 2 * TILE), left, top, TILE, TILE, cmap="gray", vmin=0, vmax=255)
        colour = LATE if scan["result"] == "late" else BAD
        st.rect(left + 1.5, top + 1.5, TILE - 3, TILE - 3, edge=colour, width=3, z=6)
        for line, onset in ((scan["onset"], True), (scan["alarm"], False)):
            if line >= 0:
                mark(st, left + 3, top + TILE * (line + 0.5) / scan["lines"], onset, TILE - 6)
        entry = scan["entry"]
        pair(st, left, top + TILE + 19, f"val_{name}", f"{entry['pixel_size_nm']:g} nm/px", 14, rest_size=12, gap=5)
        st.text(left, top + TILE + 35, entry["sample_category"].replace("_", " ").replace("dna", "DNA"), 12.5,
                color=MUTED)
        st.rect(left, top + TILE + 44, 10, 10, fill=colour, z=3)
        st.text(left + 15, top + TILE + 54, scan["text"], 13.5, "bold")
        if group["detail"] == "change":
            detail = f"{SHORT[scan['kind']]}, {scan['change']:.1f} nm"
        elif group["detail"] == "ghost":
            detail = f"{scan['change']:.1f} nm change"
        elif group["detail"] == "kind":
            detail = (f"clean, line {scan['alarm']}" if scan["kind"] == 0 else
                      f"by {scan['onset'] - scan['alarm']} lines" if scan["text"] == "Too early" else KIND[scan["kind"]])
        else:
            continue
        st.text(left, top + TILE + 71, detail, 12.5, color=MUTED)


def legend(st, x, y):
    st.text(x, y + 28, "How to read a tile", 19, "bold")
    items = (("onset", "True onset, from the label", 0, 0), ("alarm", "Our alarm", 0, 1),
             (LATE, "Caught, over 10 lines late", 250, 0), (BAD, "Missed, too early, false alarm", 250, 1))
    for what, text, dx, row in items:
        yy = y + 58 + 28 * row
        if what in ("onset", "alarm"):
            mark(st, x + dx, yy, what == "onset", width=34)
        else:
            st.rect(x + dx + 8, yy - 9, 18, 18, edge=what, width=3, z=6)
        st.text(x + dx + 44, yy + 5, text, 14)
    for k, text in enumerate(("Trace image, each line levelled by its median; the first scan line is at the top.",
                              "“+69 lines”: the alarm came 69 lines after the onset. “Measurable”: the "
                              "damaged image",
                              "first differs from the healthy one by more than 0.3 nm (the organizers’ own rule).")):
        st.text(x, y + 128 + 18 * k, text, 12.5, color=MUTED)


def main():
    scans = outcomes()
    check(scans)
    film.W, film.H = W, HEIGHT           # the stage takes its size from the film module
    st = film.Stage()
    st.fig.set_dpi(SCALE * film.DPI)     # text is measured at the saved resolution, so spacing comes out as drawn
    outcome_bars(st, scans)
    blunting(st, scans)
    st.line([SPLIT, SPLIT], [30, HEIGHT - 34], RULE, 1.6, z=1)
    wide = 4 * (TILE + GAP) + 24
    tiles(st, scans, GROUPS[0], 1, RIGHT, 16)
    tiles(st, scans, GROUPS[1], 2, RIGHT, 268)
    tiles(st, scans, GROUPS[2], 3, RIGHT + wide, 268)
    tiles(st, scans, GROUPS[3], 4, RIGHT, 556)
    legend(st, RIGHT + 3 * (TILE + GAP) + 28, 556)
    out = paths.FIGURES / f"limits_validation{'_dark' if DARK else ''}.png"
    st.fig.savefig(out, dpi=SCALE * film.DPI, facecolor=BG)
    st.close()
    for group in GROUPS:
        print(group["title"], "|", ", ".join(f"val_{s} {scans[s]['text']}" for s in group["scans"]))
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
