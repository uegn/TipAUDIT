# Catching AFM tip damage within a few scan lines

ML for Microscopy Hackathon 3 (December 2026), Challenge 3.10: SPM Tip Degradation Detection.
The data are AFM topography images. We write "damage" where the organizers write "degradation".

![Live demo of the simulated scan scan_val_007 (debris pickup at line 318, alarm at line 319), with the results on all 50 validation scans filling in below](results/figures/demo_dashboard_val_007.gif)

## What's in the dataset?

An AFM topography image is acquired one scan line at a time, and it is the surface dilated by
the tip shape. If the tip apex changes part-way through a scan, the features imaged after
that are distorted. At the line rates used here (1 to 2.5 Hz), a scan takes 7 to 17 minutes.

The organizers released 200 labelled scans (150 training, 50 validation) and keep 50 more for
a blind test. Their simulator scans a known surface with a known
tip. In a damaged scan the tip changes at one line, the **onset**, and stays changed to the
end, so the onset is known exactly.

- **Samples.** Beads, pores, gratings, fibers, bacteria and DNA. Most of these surfaces are
  synthetic. Measured data are in 13 of the 200 public scans, where a real AFM image
  serves as the surface; the simulator then scans it again with its own tip.
- **Images.** 1024 × 1024 pixels at 1 or 5 nm per pixel, with trace and retrace for every
  line. They are raw topography: the simulator adds tilt, bow, drift, line-to-line offsets,
  noise and feedback tails behind steep edges, and nothing is levelled.

Four kind of damaged tip:

| Kind | What happens to the tip at the onset | What it does to the image |
| --- | --- | --- |
| [Gradual blunting](results/figures/phase0_class1_gradual_blunting.png) | The apex radius grows a little with every line | Features slowly get wider and edges rounder |
| [Abrupt fracture](results/figures/phase0_class2_abrupt_fracture.png) | The tip end breaks off, leaving a blunter or flat apex | Edges are suddenly rounder from one line to the next |
| [Double tip](results/figures/phase0_class3_double_tip.png) | A second apex appears beside the first, up to about 40 nm away | Every feature gets an offset ghost copy |
| [Debris pickup](results/figures/phase0_class4_debris_pickup.png) | A particle sticks to the tip | Every feature takes on part of the particle's shape |

## What the detector must do

The detector watches the scan while it is being acquired, like an operator at the microscope.
After each new line it must say whether the tip has changed, before it sees the next line. The
first line where it says yes is the **alarm**.

- **Main task: raise the alarm as soon as possible after the onset.** The score is the delay,
  counted in scan lines. An alarm before the onset counts like a miss, and at most 5% of
  clean scans may raise one.
- **Secondary tasks.** Say which kind of damage it is and, once the scan is finished, estimate
  the tip apex radius on each line and the true surface (the topography before tip dilation).

Why it is hard: a tip change is only visible where a scan line crosses a feature; a flat area
looks the same with any tip. After the onset, gradual blunting takes a median of 7 lines to
change the image by more than 0.3 nm, and in 5 of the 40 public double-tip scans the images are impossible to detect with human eyes.

- Data and scoring rules: [notes/DATA_FACTS.md](notes/DATA_FACTS.md)
- Two-page summary: [docs/SUMMARY.md](docs/SUMMARY.md)
- Two-minute video script: [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md)

## Approach for Solution

Two convolutional neural networks (CNNs) answer different questions. **TipNet** checks each
new line for damage. Either TipNet or a separate spike check can raise the alarm.
**EventNet** then identifies the damage type without changing the alarm time.

![Four phases of AFM tip monitoring: set a healthy baseline, detect damage with TipNet or a spike check, classify it with EventNet, then use TipNet’s radius estimates to reconstruct the surface.](results/figures/method_phases.svg)

*On validation scan `scan_val_007`, the tip picked up debris at line 318 and the spike check
raised the alarm at line 319. Numbers under the convolution layers show output channels.*

**TipNet** (`src/tipdet/model.py`, 59k parameters) is causal: its output for a line uses only
that line and the 32 before it, never later ones.

- **What it sees.** For each line it gets four pieces of information: the height (with the
  tilt removed), how steeply the height changes along the line, the difference between the
  forward (trace) and backward (retrace) passes, and the pixel size (1 or 5 nm).
- **How it is built.** Five convolution layers (growing from 16 to 48 channels) look only
  backwards in time. Each layer reaches further into the past than the one before (1, 1, 2, 4
  and 8 lines apart), so together they cover the last 33 lines. The result for each line is
  summarised (its maximum and average) into 7 numbers: a damage score, a score for each of
  five classes (clean plus the four damage types) and an estimate of the tip radius.
- **How it was trained.** On 4,500 short scans of 320 lines that we made with the organizers'
  simulator: 3,000 using their six sample types, and 1,500 using look-alikes we built for the
  other samples found in the public scans (`src/tipdet/scenes.py`). A line counts as "damaged"
  once the tip change has altered the image by more than 0.3 nm (the organizers' rule) within
  the last 33 lines. Trained for 30 rounds (epochs) with the AdamW optimizer on a GPU. It
  never saw the public scans during training

The detector (`CombinedDetector` in `src/tipdet/detectors.py`) handles each scan in four phases.
Phases 1–2 decide when to raise the alarm; phases 3–4 add information without changing it.

1. **Learn the sample (first 10% of lines).** The tip is always healthy here. Some samples
   (e.g. DNA) already look slightly "damaged" to the CNN, so this starting score is subtracted
   from all later scores.
2. **Watch each line (until the alarm).** Two checks run after every line; if either fires,
   the alarm turns on and stays on. Together they take about 2 ms per line on one CPU core,
   while a line takes 0.4–1 s to scan.
   - *Spike check (sudden damage):* surfaces change smoothly from line to line, and a larger
     tip can only make features look taller. So a one-line upward jump, above the
     trace/retrace noise and much bigger than any earlier jump in the scan, means the tip
     changed. No neural network, one threshold, about 0.3 ms per line; it usually fires one
     line after the damage.
   - *CNN check (slow or subtle damage, e.g. gradual blunting):* fires when the CNN's damage
     score stays high for three lines in a row.

   Both thresholds are set together on the 150 training scans: the pair with the fastest alarm
   that keeps false alarms on clean scans within the allowed 5% (`models/combined.json`).
3. **Name the damage (after the alarm).** A second CNN (`EventNet`, 266k parameters; 5
   convolution layers + 2 dense layers) reads 128 lines before the alarm and 96 starting
   at the alarm. It adds two channels to TipNet’s four: the line-to-line height change and
   a mask marking which lines exist. It picks one of four damage types. We trained it on
   the same simulated strips. No alarm means "clean".
4. **Estimate tip and surface (after the last line; the only phase using the whole image).**
   TipNet’s per-line radius guesses are smoothed into one curve (sharp → growing → steady;
   it stays sharp if there was no alarm). The image is then flattened (tilt, bow, line
   offsets removed) and the tip blur is undone by erosion with that radius (Villarrubia's
   surface reconstruction, or tip deconvolution). Ghost copies from a double tip or debris
   cannot be removed this way.

Side check: on four bead scans, we estimated the tip shape from the image alone before and
after the alarm (Villarrubia's blind tip reconstruction, which gives an outer bound).

More detail: [detector](notes/PHASE3_DETECTOR.md) ·
[damage type, tip and surface](notes/PHASE4_SECONDARY.md) ·
[signals that react to damage](notes/PHASE2_SIGNALS.md)


## Results

We tested on the organizers' 50 public validation scans (40 damaged, 10 clean). Each scan was
fed to the detector line by line and scored with the organizers' own code. All thresholds,
ours and the baseline's, were set on the 150 public training scans only.


| | Organizers' baseline | **Ours** |
| --- | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** |
| Median delay, scan lines | 184 | **2.5** |
| Mean delay, scan lines | 283.2 | **112.7** |
| Caught on the onset line or the next (of 40) | 0 | **20** |
| Clean scans with a false alarm (of 10) | 1 | 1 |
| Damage type, macro-F1 (clean and the four types; 0 to 1, higher is better) | 0.25 | **0.78** |
| Tip apex radius error, nm (RMSE; blunting and fracture scans) | 11.4 | 11.6 |

![Share of damaged validation scans caught within N lines of the onset](results/figures/phase5_summary.png)

The detector needs about 2 ms per line on one CPU core, while a line takes 0.4 to 1 s to scan.
(The "ms per line" column in `results/metrics.md` is higher, because that run processed 10
scans in parallel and includes the radius and surface estimates made after the last line.)

Known limits:

- **Gradual blunting is caught late.** It is caught in 9 of 10 scans, but a median of 88 lines
  after the onset.
- **Some damage is missed.** Six of the 40 damaged validation scans raised no alarm (three of
  them double tips), and one alarm came before the onset.
- **False alarms are at the 5% limit, not below it.** 2 of the 40 public clean scans raise an
  alarm (1 of 30 training, 1 of 10 validation).
- **The tip radius and surface estimates are no better than the organizers' baseline.** The
  surface could only be checked on scans we simulated ourselves, because the public scans do
  not include the true surface.
- **The blind tip reconstruction is only a side check.** It was not compared with a baseline.
  It gives an outer bound on the tip shape, and it needs features sharper than the tip (beads
  work; gratings and pores do not).
- **The 90° rescan is not used.** Repeating the scan with the fast and slow scan axes swapped
  would separate scan-direction artifacts (feedback tails, line noise) from tip and surface
  features. The organizers' simulator can do this, but the detector has no way to ask for it.

Full tables and figures:

- All detectors, train and validation: [results/metrics.md](results/metrics.md)
- Caught within N lines: [results/phase5_summary.md](results/phase5_summary.md)
- Delay versus false alarms: [results/phase3_tradeoff.md](results/phase3_tradeoff.md)
- Damage-type confusion matrices: [results/phase4_classification.md](results/phase4_classification.md)
- Radius and surface on simulated scans: [results/phase4_reconstruction.md](results/phase4_reconstruction.md)
- Blind tip reconstruction: [results/phase4_tip_reconstruction.md](results/phase4_tip_reconstruction.md)
- Why the alarm fired, one scan per damage type plus one clean scan: `results/figures/phase3_alarm_examples.png`

## How to run

### Blind-test predictions on Linux or macOS (organizers' environment)

Inference needs Python 3.12, NumPy, SciPy and CPU-only PyTorch 2.14.1. No GPU, no internet
and no public scans are needed. In the organizers' environment (built by their
`setup_env.sh`), from the root of this repo:

```bash
pip install -r requirements.txt     # PyTorch only; Linux CPU build: add --index-url https://download.pytorch.org/whl/cpu
export TIPDET_DATA=/path/to/organizer/package     # the folder that contains code/ and data/
python scripts/make_submission.py --manifest <blind folder>/manifest.json --scans <blind folder> --out predictions.csv
```

Smoke test on five public validation scans:

```bash
python scripts/make_submission.py --practice val --limit 5 --out predictions_val_smoke.csv
```

- The threshold is fixed in `scripts/make_submission.py` (tau = 0.5000168718397554, the
  organizers' calibration rule on the 40 public clean scans). Weights and the two alarm
  thresholds are in `models/`.
- Do not run `evaluate.py`, `scripts/calibrate_combined.py` or `scripts/reproduce.ps1` before
  making predictions: they recompute thresholds on your machine.
- The detector runs on one CPU thread and uses no random numbers. `degraded`, `onset_line`
  and `predicted_class` should match ours exactly; the probability columns can differ in the
  last digits between machines.
- We developed and tested on Windows. These Linux/macOS commands follow from the code but
  were not run by us on those systems.

### Setup (Windows, once per computer)

1. Clone this repo and open it in VS Code.
2. In a PowerShell terminal at the repo root:

   ```powershell
   .\scripts\setup_data.ps1
   ```

   This downloads the organizers' package (1.68 GB) into `data/`, checks its SHA-256,
   unzips it, builds their pinned Python 3.12.16 environment and adds PyTorch
   (`requirements-extra.txt`). `data/` is not in git.
3. In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → **Enter interpreter path** →
   `data\challenge_3_10\.afm-runtime\afm-challenge-310\python.exe`

If PowerShell refuses to run the script, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Always run Python through `py.cmd` from the repo root, so everyone uses the same environment.

### Demo

```powershell
.\py.cmd -m jupyterlab                       # then open notebooks\demo.ipynb and run the cells
```

The notebook streams single validation scans and shows the alarm firing live. Its saved
outputs can be read on GitHub without running anything.

### Reproduce every number and figure

```powershell
.\scripts\reproduce.ps1                      # with the committed weights (about 25 min)
.\scripts\reproduce.ps1 -Retrain             # also regenerates the simulated data and retrains (about 2.5 h, GPU)
```

### Predictions for the blind test

```powershell
.\py.cmd scripts\make_submission.py --manifest <blind folder>\manifest.json --scans <blind folder>
```

This runs the organizers' `blind_submit.py` with our detector and writes `predictions.csv`
(about 2 minutes for 50 scans). To try it on the validation scans:
`.\py.cmd scripts\make_submission.py --practice val --out predictions_val.csv`

### Individual steps

```powershell
.\py.cmd evaluate.py                         # score every detector -> results/metrics.md (about 12 min)
.\py.cmd evaluate.py combined                # score just one
.\py.cmd -m unittest discover -s tests -v    # tests, including "no peeking at future lines"
.\py.cmd scripts\calibrate_combined.py cnn_v2   # thresholds from the training scans -> models/combined.json
.\py.cmd scripts\phase5_summary_figure.py    # headline results figure -> results/figures/
.\py.cmd scripts\make_demo_gif.py scan_val_042  # demo animation of one scan -> results/figures/
.\py.cmd scripts\phase3_tradeoff.py          # delay versus false alarms -> results/phase3_tradeoff.*
.\py.cmd scripts\phase3_explain.py           # why the alarm fired, one scan per damage type plus one clean -> results/figures/
.\py.cmd scripts\phase4_classification.py    # damage-type confusion matrices -> results/phase4_classification.md
.\py.cmd scripts\phase4_tip_reconstruction.py   # blind tip reconstruction before/after the alarm -> results/figures/
.\py.cmd scripts\phase4_reconstruction_eval.py  # radius and surface scored on simulated scans (about 8 min)
.\py.cmd scripts\train_event_classifier.py --name event_v1   # damage-type classifier (about 25 min on a GPU)
.\py.cmd scripts\make_sim_data.py --n 3000 --name train   # simulated training strips (about 18 min)
.\py.cmd scripts\train_cnn.py --name cnn_v2 --train train,trainx --holdout holdout,holdoutx --epochs 30   # about 70 min on a GPU
.\py.cmd scripts\eval_model_real.py cnn_v2   # quick offline check of a trained network on the public scans
.\py.cmd scripts\phase2_signals.py           # rank the per-line signals -> results/phase2_* (about 2 min)
.\py.cmd scripts\phase0_explore.py           # dataset facts + figures -> results/
```

## Layout

| Path | What |
| --- | --- |
| `evaluate.py` | Replays every public scan line by line through each detector and scores it with the organizers' code |
| `src/tipdet/` | Our code (`detectors.py`: detectors, `model.py`: the two small networks, `reconstruct.py`: radius fit, surface reconstruction and blind tip reconstruction, `demo.py`: live demo, `scenes.py`: our own synthetic surfaces for training data, `features.py`: per-line signals, `evaluation.py`: streaming + scoring, `io.py`: data loading) |
| `models/` | Trained network weights and the detector's thresholds (`combined.json`) |
| `scripts/` | Entry points that reproduce results |
| `notebooks/` | `demo.ipynb`: the alarm firing live on single scans |
| `docs/` | Two-page summary and video script |
| `notes/` | What we learned in each phase, open questions for the organizers |
| `results/` | Figures and metric tables |
| `tests/` | Tests: "no peeking at future lines" and the reconstruction code |
| `data/` | Organizers' package (not in git) |

## Rules we hold ourselves to

- **Online only.** A detector sees one line at a time and decides with lines `0..y` only.
  `tests/test_causality.py` fails if a detector's output for a line changes when the lines
  after it are replaced by decoys. Only the radius and surface estimates, made after the last
  line, use the whole image.
- **No leakage.** The networks are trained only on scans we simulated ourselves, never on the
  public scans. Thresholds are set on the public training scans only. Nothing was fitted on
  the validation scans, but we compared design variants on validation numbers, so validation
  is not a fully untouched test.
- **Blind-test ready.** Detectors never see `sample_source` / `sample_category` (the labels
  saying what kind of sample a scan shows), because the blind test set does not provide them.
- **Reproducible.** Fixed seeds, pinned environment, one command for every reported number.

Open questions for the organizers: [notes/QUESTIONS_FOR_SLACK.md](notes/QUESTIONS_FOR_SLACK.md)
