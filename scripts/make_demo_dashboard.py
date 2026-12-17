"""Presentation GIF, drawn with Plotly: one live demo on top, all validation results below.

    .\\py.cmd scripts\\make_demo_dashboard.py                  # demo of scan_val_007
    .\\py.cmd scripts\\make_demo_dashboard.py scan_val_008     # any validation scan
    .\\py.cmd scripts\\make_demo_dashboard.py dark             # for GitHub's dark theme (..._dark.gif)

Top: the scan streamed through CombinedDetector line by line, exactly as in scoring; it
pauses only on its alarm line (same panel as scripts/make_demo_gif_plotly.py).
Bottom left: all 50 validation scans, one column per true class. Each gets a coloured frame
for how our detector did (green: caught within 10 lines, or a clean scan with no alarm;
yellow-green: caught but late; red: missed, too early, or a false alarm). The demo scan is
outlined in orange. Bottom right: damaged scans caught per type, ours next to the
organizers' baseline. The bottom fills in while the demo runs and is complete on the last
frame. Outcomes come from the saved evaluation run (results/runs/*_val.npz, written by
evaluate.py) with the thresholds in results/metrics.json.
Needs plotly and kaleido (requirements-presentation.txt) and Chrome or Edge.
Writes results/figures/demo_dashboard_<id>.gif and a still of its last frame (.png).
"""

import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_demo_gif_plotly import DARK, GRID, INK, INK2, build, snapshot          # the live panel
from tipdet import paths
from tipdet.demo import LiveView, stream
from tipdet.io import CLASS_NAMES, load_manifest, load_scan

WIDTH, TOP_HEIGHT, BOTTOM_HEIGHT, DIVIDER = 1400, 680, 1290, 30
PAPER, PLOT = "#fafafa", "#fdfdfc"
EVERY, FAST = 16, 10
FRAME_MS, ALARM_MS, END_MS = 90, 1500, 4000
THUMB, FRAME = 89, 4
OUTCOMES = {  # key: (legend text, colour)
    "good": ("Correct: caught within 10 lines,<br>or clean scan with no alarm", (46, 158, 68)),
    "late": ("Caught, but late (over 10 lines)", (181, 211, 52)),
    "bad": ("Missed, too early, or false alarm", (192, 36, 44)),
}
HIGHLIGHT = (244, 114, 48)
COLUMNS = ["Clean", "Blunt", "Fracture", "Double<br>tip", "Debris"]
OURS, BASE = "#6a4ce2", "#666666"
DIVIDER_COLOUR, GRID_BACK = (200, 200, 200), (255, 255, 255)
if DARK:   # GitHub's dark page, with the IBM colour-blind-safe palette
    PAPER = PLOT = "#0d1117"
    for key, colour in (("good", (100, 143, 255)), ("late", (166, 200, 255)), ("bad", (220, 38, 127))):
        OUTCOMES[key] = (OUTCOMES[key][0], colour)
    HIGHLIGHT = (254, 97, 0)
    OURS, BASE = "#785ef0", "#6e7681"
    DIVIDER_COLOUR, GRID_BACK = (48, 54, 61), (13, 17, 23)


def alarms(name, key):
    """First line with p_deg >= tau per validation scan (-1 = no alarm), and the predicted class."""
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())[name][key]["tau"]
    runs = np.load(paths.RESULTS / "runs" / f"{name}_val.npz")
    out = {}
    for scan_id, p_deg in zip(runs["scan_id"], runs["p_deg"]):
        hits = np.flatnonzero(p_deg >= tau)
        out[str(scan_id)] = int(hits[0]) if hits.size else -1
    return out


def outcome(onset, alarm):
    if onset < 0:
        return "good" if alarm < 0 else "bad"
    if alarm < 0 or alarm < onset:
        return "bad"
    return "good" if alarm - onset <= FAST else "late"


def thumbnail(entry):
    trace, _ = load_scan(entry)
    trace = trace - np.median(trace, axis=1, keepdims=True)
    low, high = np.percentile(trace, [1, 99.5])
    gray = np.clip(255 * (trace - low) / max(high - low, 1e-6), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(gray).resize((THUMB, THUMB), Image.LANCZOS).convert("RGB"))


def grid_layout(entries):
    """(row, column) of every validation scan: one column per true class, scans in id order."""
    places = {}
    for column in range(len(CLASS_NAMES)):
        mine = sorted(e["scan_id"] for e in entries if e["label"]["degradation_class"] == column)
        for row, scan_id in enumerate(mine):
            places[scan_id] = (row, column)
    return places


def grid_image(thumbs, places, outcomes, revealed, demo_id):
    rows = 1 + max(r for r, _ in places.values())
    image = np.full((rows * THUMB, len(COLUMNS) * THUMB, 3), GRID_BACK, dtype=np.uint8)
    for scan_id, (r, c) in places.items():
        y, x = r * THUMB, c * THUMB
        image[y:y + THUMB, x:x + THUMB] = thumbs[scan_id]
        colours = []
        if scan_id in revealed:
            colours.append(OUTCOMES[outcomes[scan_id]][1])
        if scan_id == demo_id:
            colours.insert(0, HIGHLIGHT)          # the demo scan: orange outside, outcome inside
        for k, colour in enumerate(colours):
            a, b = k * FRAME, THUMB - k * FRAME
            block = image[y + a:y + b, x + a:x + b]
            block[:FRAME], block[-FRAME:], block[:, :FRAME], block[:, -FRAME:] = colour, colour, colour, colour
    return image


def bottom_figure(grid, counts_ours, counts_base, totals, headline):
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.09)
    height, width = grid.shape[:2]
    fig.add_trace(go.Image(z=grid, hoverinfo="skip"), row=1, col=1)
    fig.update_xaxes(range=[-0.5, width - 0.5], visible=False, constrain="domain", row=1, col=1)
    fig.update_yaxes(range=[height + 175, -80], visible=False, scaleanchor="x", constrain="domain",
                     constraintoward="top", row=1, col=1)
    for c, label in enumerate(COLUMNS):
        fig.add_annotation(x=(c + 0.5) * THUMB, y=-8, text=label, showarrow=False, yanchor="bottom",
                           font={"size": 17, "color": INK}, row=1, col=1)
    for k, (key, (text, colour)) in enumerate(OUTCOMES.items()):
        y = height + 32 + [0, 60, 100][k]
        fig.add_shape(type="rect", x0=0, x1=20, y0=y - 10, y1=y + 10, line={"color": f"rgb{colour}", "width": 4},
                      fillcolor=PAPER, row=1, col=1)
        fig.add_annotation(x=32, y=y + (13 if k == 0 else 0), text=f"{text} ({totals[key]})", showarrow=False,
                           xanchor="left", align="left", font={"size": 17, "color": INK}, row=1, col=1)

    types = ["Gradual<br>blunting", "Abrupt<br>fracture", "Double<br>tip", "Debris<br>pickup"]
    for name, counts, colour in (("Ours", counts_ours, OURS), ("Organizers' baseline", counts_base, BASE)):
        fig.add_trace(go.Bar(x=types, y=counts, name=name, marker={"color": colour}, text=[str(v) for v in counts],
                             textposition="outside", textfont={"size": 17, "color": INK}, cliponaxis=False), row=1, col=2)
    fig.update_yaxes(range=[0, 10.6], tickvals=[0, 2, 4, 6, 8, 10], gridcolor=GRID, zeroline=False,
                     row=1, col=2)
    fig.update_xaxes(showline=True, linecolor=INK2, tickfont={"size": 17, "color": INK}, row=1, col=2)
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)

    left, right = fig.get_subplot(1, 1).xaxis.domain, fig.get_subplot(1, 2).xaxis.domain
    for x, title, sub in ((0.0, "<b>All validation runs of the model</b>", "Our detector on the 50 validation scans"),
                          (right[0] - 0.035, "<b>Damaged scans caught, by type</b>",
                           "Out of 10 validation scans per type, higher is better")):
        fig.add_annotation(x=x, y=1.0, yshift=88, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           showarrow=False, text=title, font={"size": 27, "color": INK})
        fig.add_annotation(x=x, y=1.0, yshift=60, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           showarrow=False, text=sub, font={"size": 18, "color": INK})
    fig.add_annotation(x=0.0, y=1.0, yshift=30, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                       showarrow=False, text=f"<b>{headline}</b>", font={"size": 18, "color": INK})
    fig.update_layout(width=WIDTH, height=BOTTOM_HEIGHT, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font={"family": "Arial", "size": 16, "color": INK2}, margin={"l": 90, "r": 40, "t": 130, "b": 70},
                      template="plotly_dark" if DARK else None, showlegend=True, legend={"orientation": "h", "x": right[0] - 0.035, "xanchor": "left", "y": 1.0,
                                               "yanchor": "bottom", "font": {"size": 18, "color": INK}})
    return fig


def top_figure(view, snap):
    fig = build(view, snap, legend=True)
    fig.for_each_trace(lambda t: t.update(name={"Network evidence": "Network", "Spike evidence": "Spike"}.get(t.name, t.name)))
    for note in fig.layout.annotations:
        if note.text.startswith("Image so far"):
            note.text = f"Image so far  ({view.entry['pixel_size_nm']:g} nm per pixel)"
        elif note.text == snap["title"]:
            note.text = f"<b>{snap['title']}</b>"
    fig.update_layout(paper_bgcolor=PAPER, plot_bgcolor=PLOT, height=TOP_HEIGHT)
    return fig


def main():
    demo_id = ([a for a in sys.argv[1:] if a != "dark"] or ["scan_val_007"])[0]
    metrics = json.loads((paths.RESULTS / "metrics.json").read_text())
    entries = load_manifest("val")
    by_id = {e["scan_id"]: e for e in entries}
    ours = alarms("combined", "val_official_tau")
    base = alarms("organizer_baseline", "val_tau_from_train")
    onsets = {s: e["label"]["onset_line"] for s, e in by_id.items()}
    classes = {s: e["label"]["degradation_class"] for s, e in by_id.items()}
    outcomes = {s: outcome(onsets[s], ours[s]) for s in by_id}
    totals = {k: sum(v == k for v in outcomes.values()) for k in OUTCOMES}
    damaged = [s for s in by_id if onsets[s] >= 0]
    headline = f"Damaged scans caught: {sum(0 <= onsets[s] <= ours[s] for s in damaged)} of {len(damaged)}"
    places = grid_layout(entries)
    order = sorted(places, key=lambda s: places[s])            # fill row by row
    print("building thumbnails ...", flush=True)
    thumbs = {s: thumbnail(by_id[s]) for s in by_id}

    tau = metrics["combined"]["val_official_tau"]["tau"]
    view = LiveView(by_id[demo_id], tau, figsize=(2, 2), dpi=20)
    hold = round(ALARM_MS / FRAME_MS)
    snaps, ticks = [], []
    for step in stream(by_id[demo_id]):
        fired = view.add(step)
        if fired or step["y"] == view.n - 1 or step["y"] % EVERY == EVERY - 1:
            snaps.append(snapshot(view))
            ticks += [len(snaps) - 1] * (hold if fired else 1)
    view.close()
    print(view.verdict())

    def caught(alarm_of, k):
        shown = set(order[:k])
        return [sum(1 for s in shown if classes[s] == c and 0 <= onsets[s] <= alarm_of[s]) for c in range(1, 5)]

    n = len(order)
    reveal = [round(n * (t + 1) / len(ticks)) for t in range(len(ticks))]
    keys, durations = [], []
    for t, k in zip(ticks, reveal):
        if keys and keys[-1] == (t, k):
            durations[-1] += FRAME_MS
        else:
            keys.append((t, k))
            durations.append(FRAME_MS)
    durations[-1] += END_MS
    needed = sorted({k for _, k in keys})
    print(f"rendering {len(snaps)} live panels and {len(needed)} result panels for {len(keys)} frames ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        figs, files = [], {}
        for t, snap in enumerate(snaps):
            figs.append(top_figure(view, snap))
            files["top", t] = str(Path(tmp) / f"top_{t:04d}.png")
        for k in needed:
            grid = grid_image(thumbs, places, outcomes, set(order[:k]), demo_id)
            figs.append(bottom_figure(grid, caught(ours, k), caught(base, k), totals, headline))
            files["bottom", k] = str(Path(tmp) / f"bottom_{k:03d}.png")
        heights = [TOP_HEIGHT] * len(snaps) + [BOTTOM_HEIGHT] * len(needed)
        for fig, path, h in zip(figs, files.values(), heights):
            fig.update_layout(width=WIDTH, height=h)
        pio.write_images(figs, list(files.values()), scale=1)

        frames = []
        total = TOP_HEIGHT + DIVIDER + BOTTOM_HEIGHT
        for t, k in keys:
            frame = Image.new("RGB", (WIDTH, total), PAPER)
            frame.paste(Image.open(files["top", t]).convert("RGB"), (0, 0))
            y = TOP_HEIGHT + DIVIDER // 2
            frame.paste(DIVIDER_COLOUR, (40, y, WIDTH - 40, y + 2))
            frame.paste(Image.open(files["bottom", k]).convert("RGB"), (0, TOP_HEIGHT + DIVIDER))
            frames.append(frame)
        last = frames[-1].copy()
        palette = last.quantize(colors=220, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        out = paths.FIGURES / f"demo_dashboard_{demo_id.replace('scan_', '')}{'_dark' if DARK else ''}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
        last.save(out.with_suffix(".png"))
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
