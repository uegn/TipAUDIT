"""Presentation GIF, drawn with Plotly: two validation scans streamed side by side.

    .\\py.cmd scripts\\make_demo_gif_plotly.py                              # scan_val_007 and scan_val_008
    .\\py.cmd scripts\\make_demo_gif_plotly.py scan_val_030 scan_val_034    # any two practice scans

Both scans are streamed through CombinedDetector line by line, exactly as in scoring
(src/tipdet/demo.py), and each frame draws only what had been scanned so far. One row per
scan: the image so far, the evidence per line, and the damage type once the alarm fired.
The animation slows down around each true onset and alarm.
Needs plotly and kaleido (requirements-presentation.txt) and a Chrome or Edge install for
kaleido, and results/metrics.json for the threshold.
Writes results/figures/demo_<id>_<id>.gif.
"""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.demo import ALARM, FLOOR, GRID, INK, INK2, NETWORK, ONSET, SPIKE, TYPE_LABELS, LiveView, stream
from tipdet.io import load_manifest

WIDTH, ROW_HEIGHT, DIVIDER = 1400, 570, 24   # each scan is its own figure, stacked
BLOCK = 4                     # the image is shown at 1024 / BLOCK pixels per side
EVERY, NEAR = 16, 6           # a frame every 16 lines, every line this close to an onset or alarm
FRAME_MS, ALARM_MS, END_MS = 90, 1300, 3500
FONT = "Arial"
BAR = "#666666"


def shown_image(view):
    n = view.n // BLOCK
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(view.image.reshape(n, BLOCK, n, BLOCK), axis=(1, 3))


def snapshot(view):
    """Everything a frame needs from one scan at its current line."""
    y = view.y
    seen = view.image[: y + 1]
    low, high = np.percentile(seen, [1, 99.5])
    title, note = view.status()
    return {"y": y, "image": shown_image(view), "low": float(low), "high": float(max(high, low + 1e-6)),
            "evidence": view.evidence[: y + 1].copy(), "alarm": view.alarm, "fired_by": view.fired_by,
            "type_probs": None if view.type_probs is None else view.type_probs.copy(),
            "title": title, "note": note}


def build(view, snap, legend):
    """One scan: image so far (left), evidence and damage type (right)."""
    fig = make_subplots(rows=2, cols=2, specs=[[{"rowspan": 2}, {}], [None, {}]], column_widths=[0.4, 0.6],
                        row_heights=[0.62, 0.38], horizontal_spacing=0.09, vertical_spacing=0.16)
    if True:
        top, low = 1, 2
        n, y = view.n, snap["y"]
        centres = (np.arange(n // BLOCK) + 0.5) * BLOCK
        fig.add_trace(go.Heatmap(z=snap["image"], x=centres, y=centres, colorscale="gray", zmin=snap["low"],
                                 zmax=snap["high"], showscale=False, hoverinfo="skip"), row=top, col=1)
        image_axis = fig.get_subplot(top, 1)
        fig.add_shape(type="rect", x0=0, x1=n, y0=0, y1=n, fillcolor="#f3f3f3", line={"width": 0}, layer="below",
                      xref=image_axis.xaxis.plotly_name.replace("axis", ""),
                      yref=image_axis.yaxis.plotly_name.replace("axis", ""))     # not scanned yet
        fig.update_xaxes(range=[0, n], showticklabels=False, showgrid=False, zeroline=False, row=top, col=1)
        fig.update_yaxes(range=[n, 0], showgrid=False, zeroline=False, title_text="Scan line",
                         tickvals=[0, 200, 400, 600, 800, 1000], row=top, col=1)
        marks = []
        if 0 <= view.onset <= y:
            marks.append((view.onset, ONSET, "solid", f"True onset: line {view.onset}", "left", -14))
        if snap["alarm"] is not None:
            marks.append((snap["alarm"], ALARM, "dash", f"Alarm: line {snap['alarm']}", "right", 14))
        for line, colour, dash, text, side, shift in marks:
            fig.add_shape(type="line", x0=0, x1=n, y0=line, y1=line, line={"color": colour, "width": 2, "dash": dash},
                          xref=image_axis.xaxis.plotly_name.replace("axis", ""),
                          yref=image_axis.yaxis.plotly_name.replace("axis", ""))
            fig.add_annotation(x=8 if side == "left" else n - 8, y=line, yshift=shift, text=text, showarrow=False,
                               xanchor=side, font={"color": colour, "size": 13}, bgcolor="rgba(255,255,255,0.9)",
                               row=top, col=1)

        evidence = np.clip(snap["evidence"], FLOOR, None)
        lines = np.arange(evidence.shape[0])
        fig.add_trace(go.Scatter(x=lines, y=evidence[:, 1], mode="lines", line={"color": NETWORK, "width": 2.6},
                                 name="Network evidence", showlegend=legend, legendgroup="n"), row=top, col=2)
        fig.add_trace(go.Scatter(x=lines, y=evidence[:, 0], mode="lines", line={"color": SPIKE, "width": 1.4},
                                 name="Spike evidence", showlegend=legend, legendgroup="s"), row=top, col=2)
        fig.add_hline(y=view.threshold, line={"color": INK2, "width": 1.2, "dash": "dash"}, row=top, col=2)
        fig.add_annotation(x=10, y=view.threshold, yshift=11, text="Alarm threshold", showarrow=False, xanchor="left",
                           font={"color": INK2, "size": 12}, row=top, col=2)
        if 0 <= view.onset <= y:
            fig.add_vline(x=view.onset, line={"color": ONSET, "width": 2}, row=top, col=2)
        if snap["alarm"] is not None:
            fig.add_vline(x=snap["alarm"], line={"color": ALARM, "width": 2, "dash": "dash"}, row=top, col=2)
            which = 0 if snap["fired_by"] == "spike" else 1
            fig.add_trace(go.Scatter(x=[snap["alarm"]], y=[evidence[snap["alarm"], which]], mode="markers",
                                     marker={"size": 13, "color": SPIKE if which == 0 else NETWORK,
                                             "line": {"color": "white", "width": 2}}, showlegend=False),
                          row=top, col=2)
        peak = float(np.nanmax(evidence)) if evidence.size else 0.0
        fig.update_xaxes(range=[0, n - 1], title_text="Scan line", gridcolor=GRID, showgrid=False, zeroline=False,
                         row=top, col=2)
        fig.update_yaxes(range=[FLOOR, max(4.0, peak + 1.5)], gridcolor=GRID, zeroline=False, row=top, col=2)

        probs = snap["type_probs"]
        values = np.zeros(4) if probs is None else probs
        texts = ["" if probs is None else f"{100 * v:.0f}%" for v in values]
        fig.add_trace(go.Bar(x=values, y=TYPE_LABELS, orientation="h", marker={"color": BAR}, text=texts,
                             textposition="auto", textfont={"size": 13}, insidetextfont={"color": "white"},
                             outsidetextfont={"color": INK}, showlegend=False, width=0.62, cliponaxis=False),
                      row=low, col=2)
        if probs is None:
            fig.add_annotation(x=0.5, y=1.5, text="No alarm so far", showarrow=False,
                               font={"color": INK2, "size": 14}, row=low, col=2)
        fig.update_xaxes(range=[0, 1.0], tickvals=[0, 0.5, 1.0], ticktext=["0%", "50%", "100%"], gridcolor=GRID,
                         zeroline=False, row=low, col=2)
        fig.update_yaxes(autorange="reversed", showgrid=False, row=low, col=2)

        # Row heading: scan, then the live status line, as in the notebook demo.
        heading_y = fig.get_subplot(top, 1).yaxis.domain[1]
        alarmed = snap["alarm"] is not None
        fig.add_annotation(x=0, y=heading_y + 0.115, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           showarrow=False, text=snap["title"], font={"size": 19, "color": ALARM if alarmed else INK})
        fig.add_annotation(x=0, y=heading_y + 0.065, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           showarrow=False, text=snap["note"], font={"size": 13.5, "color": INK2})
        fig.add_annotation(x=0, y=heading_y + 0.012, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                           showarrow=False, font={"size": 13, "color": INK},
                           text=f"Image so far  ({view.entry['scan_id']}, {view.entry['pixel_size_nm']:g} nm per pixel)")
        evidence_domain = fig.get_subplot(top, 2).yaxis.domain[1]
        fig.add_annotation(x=fig.get_subplot(top, 2).xaxis.domain[0], y=evidence_domain + 0.012, xref="paper",
                           yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                           text="Evidence of damage", font={"size": 13, "color": INK})
        type_domain = fig.get_subplot(low, 2).yaxis.domain[1]
        fig.add_annotation(x=fig.get_subplot(low, 2).xaxis.domain[0], y=type_domain + 0.012, xref="paper",
                           yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                           text="Damage type", font={"size": 13, "color": INK})

    fig.update_layout(width=WIDTH, height=ROW_HEIGHT, template="plotly_white", font={"family": FONT, "color": INK2, "size": 12},
                      plot_bgcolor="white", paper_bgcolor="white", margin={"l": 70, "r": 30, "t": 100, "b": 48},
                      bargap=0.3, legend={"orientation": "h", "x": 1.0, "xanchor": "right", "y": 1.0,
                                          "yanchor": "bottom", "font": {"size": 13, "color": INK}},
                      showlegend=legend)
    fig.update_xaxes(row=1, col=2, showline=True, linecolor=GRID)
    return fig


def main():
    ids = sys.argv[1:] or ["scan_val_007", "scan_val_008"]
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["val_official_tau"]["tau"]
    entries = {e["scan_id"]: e for split in ("val", "train") for e in load_manifest(split)}
    views = [LiveView(entries[i], tau, figsize=(2, 2), dpi=20) for i in ids]
    snaps, durations = [], []
    for steps in zip(*(stream(entries[i]) for i in ids)):
        fired, near = False, False
        for view, step in zip(views, steps):
            fired |= view.add(step)
            y = step["y"]
            near |= (view.onset >= 0 and abs(y - view.onset) <= NEAR) or \
                    (view.alarm is not None and y - view.alarm <= NEAR)
        y = steps[0]["y"]
        last = y == views[0].n - 1
        if fired or near or last or y % EVERY == EVERY - 1:
            snaps.append([snapshot(v) for v in views])
            durations.append(END_MS if last else ALARM_MS if fired else FRAME_MS)
    for view in views:
        view.close()
        print(view.verdict())
    print(f"rendering {len(snaps)} frames with plotly ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        figs, files = [], []
        for k, snap in enumerate(snaps):
            for r, (view, one) in enumerate(zip(views, snap)):
                figs.append(build(view, one, legend=r == 0))
                files.append(str(Path(tmp) / f"frame_{k:04d}_{r}.png"))
        pio.write_images(figs, files, width=WIDTH, height=ROW_HEIGHT, scale=1)
        rows = len(views)
        frames = []
        for k in range(len(snaps)):
            frame = Image.new("RGB", (WIDTH, rows * ROW_HEIGHT + (rows - 1) * DIVIDER), "white")
            for r in range(rows):
                frame.paste(Image.open(files[k * rows + r]).convert("RGB"), (0, r * (ROW_HEIGHT + DIVIDER)))
                if r:
                    y = r * (ROW_HEIGHT + DIVIDER) - DIVIDER // 2
                    frame.paste((228, 228, 228), (40, y, WIDTH - 40, y + 2))
            frames.append(frame)
        last = frames[-1].copy()
        palette = frames[-1].quantize(colors=200, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        out = paths.FIGURES / f"demo_{'_'.join(i.replace('scan_', '') for i in ids)}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
        last.save(out.with_suffix(".png"))
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
