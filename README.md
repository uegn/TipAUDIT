# Catching AFM tip damage within a few scan lines

ML for Microscopy Hackathon 3 (December 2026), Challenge 3.10: SPM Tip Degradation Detection.
The data are AFM topography images. We write "damage" where the organizers write "degradation".

![Live demo of the simulated scan scan_val_007 (debris pickup at line 318, alarm at line 319), with the results on all 50 validation scans filling in below](results/figures/demo_dashboard_val_007.gif)

## What's in the dataset?

An AFM topography image is acquired one scan line at a time, and it is the surface dilated by
the tip shape. If the tip apex changes part-way through a scan, the features imaged after
that are distorted. At the line rates used here (1 to 2.5 Hz), a scan takes 7 to 17 minutes.

The organizers released 200 labelled scans (150 training, 50 validation) and keep 50 more for
a blind test. All of them are simulated: their simulator scans a known surface with a known
tip. In a damaged scan the tip changes at one line, the **onset**, and stays changed to the
end, so the onset is known exactly.

- **Samples.** Beads, pores, gratings, fibers, bacteria and DNA. Most of these surfaces are
  synthetic. The only measured data are in 13 of the 200 public scans, where a real AFM image
  of DNA serves as the surface; the simulator then scans it again with its own tip.
- **Images.** 1024 × 1024 pixels at 1 or 5 nm per pixel, with trace and retrace for every
  line. They are raw topography: the simulator adds tilt, bow, drift, line-to-line offsets,
  noise and feedback tails behind steep edges, and nothing is levelled.

There are 40 public scans of each of five kinds:

| Kind | What happens to the tip at the onset | What it does to the image |
| --- | --- | --- |
| Clean | Nothing | Nothing |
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
change the image by more than 0.3 nm, and in 5 of the 40 public double-tip scans the image
never changes by that much.

- Data and scoring rules: [notes/DATA_FACTS.md](notes/DATA_FACTS.md)
- Two-page summary: [docs/SUMMARY.md](docs/SUMMARY.md)
- Two-minute video script: [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md)

## Method

The detector (`CombinedDetector` in `src/tipdet/detectors.py`) runs two tests on
every new line, the spike alarm and the network alarm, and raises the alarm as soon as either
one fires. Once raised, the alarm stays on for the rest of the scan.

1. **Spike alarm.** Because the image is the surface dilated by the tip (tip convolution), a
   tip that has just become larger (blunter, or with a second apex or a particle on it) can
   only raise the measured height relative to the background, never lower it: features get
   wider and pits shallower. The surface itself
   changes smoothly from one line to the next. So the alarm looks for a sudden height jump
   between consecutive lines that is upward only, stands out of the noise and is several times
   larger than any earlier jump in the same scan. It fires on the line after an abrupt tip
   change. It has no trained weights, only a calibrated threshold.
2. **Network alarm.** A small convolutional neural network (CNN, 59,000 parameters) sees the
   current line and the 32 before it, never a later one (it is causal). It covers what the
   spike alarm misses: gradual blunting and small changes with no sudden jump. It fires only
   when its damage score stays high for three lines in a row. It is trained only on 4,500 short
   scans we simulated ourselves with the organizers' simulator (on their surface types and on
   look-alike surfaces of our own), never on the 200 public scans (150 training, 50 validation)
   the organizers released.
3. **Each scan is its own control.** In this challenge the onset never falls in the first 10%
   of a scan, so those lines always show an undamaged tip. If the network's damage score there
   is already higher than on a typical clean scan (some surfaces simply look blunt to it), that
   excess is subtracted from its later scores.

Once the alarm is raised, a second small network names the damage type (gradual blunting,
abrupt fracture, double tip or debris pickup) from a 224-line window around the alarm line:
the 128 lines before it and the 96 lines from it on. Its answer therefore comes once those
lines have been scanned, or at the end of the scan.

After the last line, the detector returns two estimates. The first is the tip apex radius
on each line: the alarm network's per-line guess, smoothed by a simple curve fit. The second
is the surface: the image is levelled (line offsets, tilt and bow removed) and then eroded
with a single-apex tip of that radius (Villarrubia's surface reconstruction, or tip
deconvolution). This cannot remove the ghost features of a double tip or debris.

Separately, as an offline check on four public bead scans, we ran our own implementation of
Villarrubia's blind tip reconstruction on the lines before and after the alarm. It estimates
an outer bound on the tip shape from the image alone.

- How the detector works, and what it still gets wrong: [notes/PHASE3_DETECTOR.md](notes/PHASE3_DETECTOR.md)
- Damage type, tip radius, surface and tip shape: [notes/PHASE4_SECONDARY.md](notes/PHASE4_SECONDARY.md)
- Which per-line signals react to the onset: [notes/PHASE2_SIGNALS.md](notes/PHASE2_SIGNALS.md)

## Results

The numbers are for the organizers' 50 public validation scans (40 damaged, 10 clean). Each
scan was streamed line by line through the organizers' harness and scored with their code.
Thresholds, for our detector and for the baseline (0.50), were set on the 150 public training
scans only.

Delay is the number of scan lines from the true onset to the alarm, and "caught" means the
alarm came at or after the onset, however late. A scan with no alarm, or with an alarm before
the onset, is not left out of the median and mean: it counts as all the lines left after the
onset.

| | Organizers' baseline | **Ours** |
| --- | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** |
| Median delay, lines | 184 | **2.5** |
| Mean delay, lines | 283.2 | **112.7** |
| Caught on the onset line or the next (of 40) | 0 | **20** |
| Clean scans with a false alarm (of 10) | 1 | 1 |
| Damage type, macro-F1 (5 classes including clean; 1 is perfect) | 0.25 | **0.78** |
| Tip apex radius error (RMSE), nm (blunting and fracture scans) | 11.4 | 11.6 |

![Share of damaged validation scans caught within N lines of the onset](results/figures/phase5_summary.png)

The detector needs about 2 ms per line on one CPU core when a single scan is processed on its
own. The "ms per line" column in `results/metrics.md` is higher, because that run processed 10
scans in parallel and includes the radius and surface estimates, which are computed once after
the last line.

Known limits:

- **Gradual blunting and small changes are caught late.** Blunting is caught in 9 of 10 scans,
  but a median of 88 lines after the onset. Six of the 40 damaged validation scans were missed
  (three of them double tips), and one alarm came before the onset.
- **False alarms are at the 5% limit, not below it:** 2 of the 40 public clean scans raise an
  alarm (1 of 30 training, 1 of 10 validation).
- **Our tip radius and surface estimates are on par with the organizers' baseline, not better.**
  The surface could only be scored on scans we simulated ourselves, because the public scans
  come without the true surface. The blind tip reconstruction was not compared with a baseline;
  it gives an outer bound on the tip shape and needs features sharper than the tip (beads
  work; gratings and pores do not).
- **The 90° rescan is not used.** A second scan with the fast and slow scan axes swapped
  separates scan-direction artifacts (feedback tails, line noise) from tip and surface
  features. The organizers' simulator offers one, but the detector interface has no way to
  request it.

Full tables and figures:

- All detectors, train and validation: [results/metrics.md](results/metrics.md)
- Caught within N lines: [results/phase5_summary.md](results/phase5_summary.md)
- Delay versus false alarms: [results/phase3_tradeoff.md](results/phase3_tradeoff.md)
- Damage-type confusion matrices: [results/phase4_classification.md](results/phase4_classification.md)
- Radius and surface on simulated scans: [results/phase4_reconstruction.md](results/phase4_reconstruction.md)
- Blind tip reconstruction: [results/phase4_tip_reconstruction.md](results/phase4_tip_reconstruction.md)
- Why the alarm fired, one scan per damage type plus one clean scan: `results/figures/phase3_alarm_examples.png`

## How to run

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
.\py.cmd scripts\phase0_explore.py           # dataset facts + figures -> results/```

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
