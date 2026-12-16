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

## Method

The detector (`CombinedDetector` in `src/tipdet/detectors.py`) works through each scan in four
phases, in the order the lines arrive. Phases 1 and 2 decide when to raise the alarm; phases 3
and 4 add extra information and never change the alarm.

At its core is a small **CNN** (convolutional neural network, `TipNet` in `src/tipdet/model.py`,
59,000 parameters). It runs on every line from the start of the scan, reading the newest line
and the 32 before it, never later ones. For each line it gives three outputs: a damage score,
a guess of the tip radius, and a first guess at the damage type. It was trained only on 4,500
scans we simulated with the organizers' simulator, never on the public scans.

![The network alarm: a small causal CNN that reads the current scan line and the 32 before it, and gives a damage score, a tip apex radius and a first guess at the damage type for every line](results/figures/model_architecture.svg)

### Phase 1: Get to know the sample (first 10% of the scan)

The tip is always healthy in the first 10% of a scan, so these lines show what this sample
looks like with a good tip. Some samples, such as DNA, look a little "damaged" to the CNN even
then. The detector notes the CNN's starting score and subtracts it from later scores, so the
sample itself does not trigger an alarm.

### Phase 2: Watch each new line (until the alarm)

After every line, before the next one arrives, two checks run. If either fires, the alarm goes
on and stays on.

- **Spike check, for sudden damage.** A sample's surface changes smoothly from line to line;
  a tip that breaks or picks up a particle changes the image all at once. A larger tip can
  only make features look taller, never shorter. So this check looks for an upward jump between
  two lines that is much bigger than any jump seen earlier in the scan. It usually fires one
  line after the damage. It is simple statistics with one threshold, no neural network.
- **CNN check, for slow or subtle damage.** The CNN's damage score catches what the spike
  check misses, such as a tip that slowly gets blunter. It fires only if the score stays high
  for three lines in a row.

Both thresholds are set on the 150 training scans, as the pair that raises the alarm fastest
while staying within the allowed 5% of false alarms on clean scans (`models/combined.json`).

### Phase 3: Name the damage (after the alarm)

A second, larger CNN (`EventNet`, 266,000 parameters) looks at the lines around the alarm
(128 before, 96 after) and says which of the four kinds of damage it is. A scan with no alarm
is reported as clean.

### Phase 4: Estimate the tip and the true surface (after the last line)

This is the only phase that uses the whole image.

- **Tip size.** The CNN's per-line guesses of the tip radius are smoothed into one simple
  curve: sharp, then growing (slowly or all at once), then steady.
- **True surface.** The image is flattened (tilt, bow and line offsets removed), then the
  blurring from the tip is undone using the estimated tip size (Villarrubia's surface
  reconstruction). This cannot remove the "ghost" copies made by a double tip or debris.

As a side check on four bead scans, we also estimated the tip's shape from the image alone
before and after the alarm (Villarrubia's blind tip reconstruction).

More detail:
[the detector](notes/PHASE3_DETECTOR.md) ·
[damage type, tip and surface](notes/PHASE4_SECONDARY.md) ·
[which signals react to damage](notes/PHASE2_SIGNALS.md)


![The network alarm: a small causal CNN that reads the current scan line and the 32 before it, and gives a damage score, a tip apex radius and a first guess at the damage type for every line](results/figures/model_architecture.svg)


## Results

We tested on the organizers' 50 public validation scans (40 damaged, 10 clean). Each scan was
fed to the detector line by line and scored with the organizers' own code. All thresholds,
ours and the baseline's, were set on the 150 public training scans only.

How to read the table:

- **Delay** is the number of scan lines between the true onset and the alarm.
- **Caught** means the alarm came at or after the onset, however late.
- A scan with no alarm, or with an alarm before the onset, still counts in the median and the
  mean. Its delay is all the lines left after the onset.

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
