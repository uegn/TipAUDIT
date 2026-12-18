# TipAUDIT: catching AFM tip damage within a few scan lines

**TipAUDIT** stands for **Tip** **AU**to **D**etection and **I**dentifying **T**ool. It
watches an AFM scan while it is being acquired, raises an alarm when the tip gets damaged
(detection), and names the kind of damage (identification).

ML for Microscopy Hackathon 3 (December 2026), Challenge 3.10: SPM Tip Degradation Detection.
The data are AFM topography images. We write "damage" where the organizers write "degradation".

Team: Giang Vũ, Minh Phạm, Duy Nguyễn

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_live_val_007_dark.gif">
  <img src="results/figures/demo_live_val_007.gif" alt="Live demo of the simulated scan scan_val_007: debris pickup at line 318, alarm at line 319, damage type named as debris pickup">
</picture>

**Blind test:** replay all 50 blinded scans line by line on the
[interactive results page](https://uegn.github.io/TipAUDIT/).

**Why it matters:** stopping at our alarm would have spared 74% of the lines that the
validation scans recorded with a damaged tip. An alarm with a named damage type is the
trigger automated SPM needs to pause, exchange or condition the tip, and resume. More in the
[summary](docs/SUMMARY.md).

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

The detector combines a physics-based spike check with two small convolutional neural
networks (CNNs). **TipNet** scores every new line for damage; either TipNet or the spike check
can raise the alarm. **EventNet** then names the damage type without changing the alarm time.
Each scan passes through four phases (`CombinedDetector` in `src/tipdet/detectors.py`):
phases 1–2 decide when the alarm is raised, phases 3–4 add information afterwards.

The four animations follow one validation scan: `scan_val_007`, kinetoplast DNA at 1 nm per
pixel and 0.58 s per line, where the tip picks up debris at line 318. Every number shown is
taken from the detector's actual run on that scan.

### Phase 1: learn the sample's baseline (first 10% of lines)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase1_baseline_val_007_dark.gif">
  <img src="results/figures/method_phase1_baseline_val_007.gif" alt="Phase 1 on scan_val_007: TipNet's damage score over the first 102 lines, its median compared with the median of clean training scans">
</picture>

In this dataset the tip never changes in the first 10% of a scan, so these lines show what a
healthy tip sees on this sample. Some surfaces, such as dense DNA networks, already look
slightly "blunt" to TipNet. The detector therefore takes the median damage score of the
healthy lines and compares it with the median over clean training scans. Any excess is
subtracted from all later scores, much like zeroing an offset before a measurement. On this
scan the two medians nearly agree (−1.926 against −1.944), so the correction is only 0.017.

### Phase 2: detect damage (every new line, until the alarm)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase2_detect_val_007_dark.gif">
  <img src="results/figures/method_phase2_detect_val_007.gif" alt="Phase 2 on scan_val_007: TipNet's layer activations and damage score next to the spike check's height jump, joined by an OR gate that raises the alarm at line 319">
</picture>

Two independent checks run after each line. If either fires, the alarm turns on and stays on.

- **Spike check (sudden damage; no neural network).** A surface changes smoothly from one
  line to the next, and a larger tip can only make features appear taller (dilation). A
  one-line upward height jump that exceeds the trace/retrace noise and is far larger than
  any earlier jump in the same scan therefore points to the tip, not the sample.
- **TipNet (slow or subtle damage).** A causal CNN reads the newest line and the 32 before
  it, never later ones. It fires when its damage score stays above the threshold for three
  lines in a row.

In the animation the spike check fires at line 319, one line after the debris pickup: its
jump score reaches 11.8 against a threshold of 4.5, where no earlier line exceeded 0.7.
TipNet alone would have fired at line 328. Both checks together take about 2 ms per line on
one CPU core, while a line takes 0.4–1 s to scan. The two thresholds are set jointly on the
150 training scans: the pair with the fastest alarm that keeps false alarms on clean scans
within the allowed 5% (`models/combined.json`).

**TipNet in detail** (`src/tipdet/model.py`, 59k parameters):

- **Input.** Four channels per line: height with the tilt removed, slope along the fast-scan
  axis, trace minus retrace, and the pixel size (1 or 5 nm).
- **Architecture.** Five convolution layers (16 to 48 channels) that look only backwards
  along the slow-scan axis, with line spacings of 1, 1, 2, 4 and 8, so together they cover
  33 lines. Max and mean pooling along the line give 7 outputs: a damage score, scores for
  five classes (clean plus the four damage types) and a tip-radius estimate.
- **Training.** 4,500 simulated strips of 320 lines from the organizers' simulator: 3,000 on
  their six sample types and 1,500 on look-alikes we built for the other samples in the
  public scans (`src/tipdet/scenes.py`). A line is labelled "damaged" once the tip change
  has altered the image by more than 0.3 nm (the organizers' rule) within the last 33 lines.
  30 epochs with AdamW. TipNet never saw the public scans during training.

### Phase 3: classify the damage (after the alarm)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase3_classify_val_007_dark.gif">
  <img src="results/figures/method_phase3_classify_val_007.gif" alt="Phase 3 on scan_val_007: EventNet reads 224 lines around the alarm as six input images and answers debris pickup with 96%">
</picture>

One line is too little to tell a fracture from a double tip, so the detector waits for 96
more lines and then runs **EventNet** once (266k parameters; 5 convolution layers, pooling
and 2 dense layers). EventNet reads 224 lines, 128 before the alarm and 96 from it on, so it
can compare the same kind of features imaged before and after the tip change. Its input has
TipNet's four channels plus the line-to-line height change and a mask of which lines exist.
It was trained on the same simulated strips and picks one of the four damage types; a scan
without an alarm is reported as clean. Here it answers debris pickup with 96%, which is
correct. The alarm line is not revised.

### Phase 4: estimate the tip and the surface (after the last line)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase4_reconstruct_val_007_dark.gif">
  <img src="results/figures/method_phase4_reconstruct_val_007.gif" alt="Phase 4 on scan_val_007: a radius curve fitted to TipNet's per-line estimates, the estimated tip shape, then the flattened image eroded with the fitted tip, shown on a close-up at the edge of the DNA network">
</picture>

This is the only phase that uses the whole image, and the least mature part of our method.
It is our attempt to go one step beyond the alarm: to estimate the damaged tip and to correct
the image with it. The close-up sits on the lower right edge of the DNA network, with the
network on the left and bare substrate on the right.

- **Tip radius.** We try to describe the tip with one radius per line. TipNet's noisy
  per-line radius estimates are fitted with one simple curve: sharp, then growing, then
  steady (it stays sharp if there was no alarm). Here the fit grows from 2 nm and levels off
  at 7.1 nm at line 414.
- **Tip shape.** We assume a 15° cone with a rounded apex of the fitted radius.
- **Surface.** The image is flattened (tilt, bow and line offsets removed) and then eroded
  with that tip, which is Villarrubia's surface reconstruction, often called tip
  deconvolution. Along the close-up line it lowers the recorded heights by up to 0.9 nm and
  narrows the bumps at the network's edge.

On this scan the result is modest, and we do not claim more. Debris does not simply round
the tip, so the fitted radius only describes the added blur, and the ghost shapes the debris
draws stay in the image. Erosion also cannot recover what the tip never touched. Over the
blunting and fracture validation scans our radius error is 11.6 nm, no better than the
organizers' baseline (11.4 nm).

A simpler case shows what the approach can do: `scan_val_029`, a grating whose tip fractures
at line 185 ([animation](results/figures/method_phase4_reconstruct_val_029_dark.gif),
[light version](results/figures/method_phase4_reconstruct_val_029.gif)). It is simpler
because a fracture leaves a single, blunter apex, which one radius describes well, and
because the step edges of a grating show the correction clearly. There the fit jumps from
2 nm to 20.1 nm at the alarm, and the simulated tip really broke to 19.7 nm. A trench that
the blunt tip records as 28 nm wide at half depth is 56 nm wide after erosion, close to the
54 nm the sharp tip recorded on the same grating before the damage.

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

### All 50 validation scans

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/results_validation_dark.gif">
  <img src="results/figures/results_validation.gif" alt="All 50 validation scans in one row per true class, each framed by how the detector did, next to a bar chart of damaged scans caught per type for our detector and the organizers' baseline">
</picture>

Left: every validation scan, one row per true class, framed by outcome. 32 are correct
(damage caught within 10 lines of the onset, or a clean scan with no alarm), 10 are caught
but more than 10 lines late, and 8 are wrong (missed, alarm before the onset, or a false
alarm on a clean scan). Right: damaged scans caught per type, out of 10 each. The largest
gains over the baseline are for abrupt fracture (9 against 3) and double tip (7 against 0).

### One example per damage type

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_types_val_dark.gif">
  <img src="results/figures/demo_types_val.gif" alt="Four validation scans streamed line by line, one per damage type, each with the image so far, the evidence from TipNet and the spike check, and the named damage type">
</picture>

Four validation scans (`scan_val_033`, `028`, `008` and `030`), streamed through the detector
line by line as in scoring. Each panel
shows the image so far, the evidence from TipNet ("network") and from the spike check, and
EventNet's answer once the alarm is up.

Blunting builds up over many lines, so TipNet's evidence rises slowly and the alarm comes 25
lines after the onset. The fracture scan is a weak case: the alarm is 133 lines late and
EventNet cannot decide between blunting and fracture. The double tip and the debris pickup
are caught within 4 lines and 1 line.

The detector needs about 2 ms per line on one CPU core, while a line takes 0.4 to 1 s to scan.
(The "ms per line" column in `results/metrics.md` is higher, because that run processed 10
scans in parallel and includes the radius and surface estimates made after the last line.)

Full tables and figures:

- All detectors, train and validation: [results/metrics.md](results/metrics.md)
- Caught within N lines: [results/phase5_summary.md](results/phase5_summary.md)
- Delay versus false alarms: [results/phase3_tradeoff.md](results/phase3_tradeoff.md)
- Damage-type confusion matrices: [results/phase4_classification.md](results/phase4_classification.md)
- Radius and surface on simulated scans: [results/phase4_reconstruction.md](results/phase4_reconstruction.md)
- Blind tip reconstruction: [results/phase4_tip_reconstruction.md](results/phase4_tip_reconstruction.md)
- Why the alarm fired, one scan per damage type plus one clean scan: `results/figures/phase3_alarm_examples.png`

## Honest failure analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_failures_val_dark.gif">
  <img src="results/figures/demo_failures_val.gif" alt="Two validation scans streamed line by line. Left: a gradual blunting whose alarm comes 130 lines after the onset. Right: a double tip that never raises an alarm">
</picture>

Left, a hard case (`scan_val_006`, gradual blunting): TipNet's evidence creeps up to the
threshold and the alarm comes 130 lines after the onset. Right, a missed case
(`scan_val_036`, double tip): the ghost copies are visible in the image, but neither the spike
check nor TipNet reacts in the 697 lines that follow.

### Slow damage and sudden damage fail in different ways

| Validation scans | Gradual (blunting) | Abrupt (fracture, double tip, debris) |
| --- | ---: | ---: |
| Caught | 9 of 10 | 24 of 30 |
| Alarm raised by the spike check / by TipNet | 0 / 9 | 20 / 4 |
| Caught on the onset line or the next | 0 | 20 |
| Median delay of the caught scans, lines | 70 | 1 |

The 150 training scans show the same split: 0 of 30 blunting scans and 60 of 90 abrupt scans
are caught within one line (median delay 51 lines against 1). Blunting is always late and
rarely missed. An abrupt change is caught at once or, if it is weak, not at all.
(The blunting median of 88 lines in the figure below is the official score, which also counts
the missed scan.)

### Why gradual blunting is late

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/blunting_delay_dark.png">
  <img src="results/figures/blunting_delay.png" alt="Left: median alarm delay per damage type, 88 lines for gradual blunting against 1 to 2.5 for the others. Right: the ten gradual-blunting validation scans from onset to alarm, each with the line where the change first becomes measurable">
</picture>

Each bar is one blunting scan, from the true onset to our alarm. The short vertical mark is the line
where the change first becomes measurable. The delay has three parts, and only the last one
is a design choice.

1. **At first there is nothing to see.** The apex radius grows a little on every line. On the
   validation scans the change passes 0.3 nm a median of 16 lines after the onset (1 to 70).
2. **Then the evidence builds up slowly.** The alarm comes a median of 54 lines after the
   change is measurable. By then the true apex radius has grown from 2 nm to a median of
   10 nm (2.5 to 19 nm), so the lines in between are already degraded. This is the part a
   better detector should shorten.
3. **We ask the evidence to persist.** TipNet must stay above its threshold for three lines,
   and the threshold is set by the false-alarm limit. On a real instrument the apex can
   switch for a few lines over a feature and recover, and those lines are data worth
   keeping, so an alarm should mean a lasting change. The challenge scans contain no such
   reversible events, so this benefit is not tested here, and it accounts for 3 of the lines.

Per-scan numbers: [results/failure_analysis.md](results/failure_analysis.md), made by
`scripts/failure_analysis.py`. GIF: `scripts/make_demo_failures.py`. Figure:
`scripts/make_limits_figure.py`.

## Other limitations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/limits_validation_dark.png">
  <img src="results/figures/limits_validation.png" alt="Image tiles of ten validation scans that are caught late, missed, alarmed too early or falsely alarmed, in three groups by cause, each with the true onset and our alarm drawn on the image">
</picture>

Besides the eight late or missed blunting scans above, ten more validation scans are not
handled correctly: 3 caught more than 10 lines late, 5 missed, 1 alarm before the onset and
1 false alarm. The figure shows all ten.

1. **Small changes at 5 nm per pixel.** On thin fibers and DNA strands the damaged tip changes
   the image by at most 1.9–2.7 nm. Three scans are caught 44–261 lines late, one is missed.
2. **Double tip with little to see.** Three double tips are missed. Their ghost copies change
   the image by 0.3–5.1 nm, and in `scan_val_026` never by more than the visibility limit.
   A likely reason is that a second apex which sits higher than the first only touches
   tall features, so on a low sample it draws faint ghosts or none. Such a tip, or a ghost
   that falls on flat ground, makes no one-line jump and no blur. Only 16 of the 30 training
   double tips are caught.
3. **The scene itself misleads.** Large smooth bacteria hide a debris pickup and cause the
   only false alarm on a clean scan. A flat-topped shape sets off the spike check 242 lines
   before the real damage.

Not shown in the figure:

- **False alarms are at the 5% limit:** 2 of the 40 public clean scans raise an alarm.
- **Type errors are among the abrupt types.** The named type is right on gradual versus
  abrupt in 32 of the 33 caught validation scans, and on the exact type in 30. Over all 129
  caught public scans it is 126 and 112, so nearly all errors confuse fracture, double tip
  and debris pickup with one another.
- **Tip radius and surface estimates are no better than the organizers' baseline.** A radius
  describes a tip with one apex, as after blunting or a fracture. A double tip or picked-up
  debris adds a second contact point, which draws a ghost copy of every feature; a radius
  cannot describe that, and the ghosts stay in the reconstructed surface. The surface could
  only be checked on scans we simulated ourselves.
- **The blind tip reconstruction is only a side check.** It gives an outer bound on the tip
  shape and needs features sharper than the tip.

Next steps: add up weak evidence over many lines for slow damage (a first attempt caused
early alarms), train on more scenes with thin fibers and large smooth features, and use a 90°
rescan to confirm a slow alarm (the simulator offers one, but the detector cannot request it).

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

To regenerate the Plotly GIFs in this README, install the optional
[presentation dependencies](requirements-presentation.txt) with
`.\py.cmd -m pip install -r requirements-presentation.txt`. Kaleido also needs Chrome or Edge.
These extras are not needed for predictions or the notebook.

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

Our predictions for the organizers' 50 blinded scans are in [predictions.csv](predictions.csv).
`.\py.cmd scripts\make_blind_page.py --blind <blind folder>` rebuilds the interactive page
(`docs/index.html`) from the same run.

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
| `docs/` | Interactive blind-test replay, summary and video script |
| `notes/` | Dataset facts and technical notes for each phase |
| `results/` | Figures and metric tables |
| `tests/` | Tests: "no peeking at future lines" and the reconstruction code |
| `data/` | Organizers' package (not in git) |
| [`obsolete/`](obsolete/) | Superseded figures, presentation drafts and historical notes; not needed to run the project |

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
