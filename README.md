# Catching AFM tip damage within a few scan lines

ML for Microscopy Hackathon 3 (December 2026), Challenge 3.10: SPM Tip Degradation Detection.

![Debris pickup: the tip picks up debris at line 318 and the alarm fires at line 319](results/figures/demo_scan_val_007.gif)

![Double tip: the tip grows a second point at line 624 and the alarm fires at line 628](results/figures/demo_scan_val_008.gif)

## Problem

An AFM builds its image one scan line at a time. If the tip blunts, fractures, grows a second
apex or picks up debris part-way through, every later line is distorted. The task is to raise
an alarm **online**, as few lines as possible after the damage starts, using only the lines
scanned so far. Secondary tasks: name the damage type and reconstruct the tip after the onset.

- Data and scoring rules: [notes/DATA_FACTS.md](notes/DATA_FACTS.md)
- Two-page summary: [docs/SUMMARY.md](docs/SUMMARY.md)
- Two-minute video script: [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md)

## Method

The detector (`CombinedDetector` in `src/tipdet/detectors.py`) watches every new line with two
alarms and fires when either one does.

1. **Spike alarm.** A damaged tip can only add height, and the sample changes smoothly from
   one line to the next. A sudden upward jump across a line, larger than anything seen earlier
   in the same scan, fires the alarm on the line after an abrupt change. No training.
2. **Network alarm.** A small causal CNN (59,000 parameters) looks at the last 33 lines and
   reacts to the blurred or doubled look of slow blunting and weak changes. It is trained only
   on scans made with the organizers' simulator, never on the public scans.
3. **Each scan is its own control.** Damage cannot start in the first 10% of a scan, so the
   network's suspicion there is subtracted from its later scores.

After the alarm, a second small network names the damage type from the lines around the
alarm. After the scan, the detector estimates the tip radius per line and a levelled,
tip-corrected surface. Villarrubia's blind tip reconstruction compares the tip shape before
and after the alarm.

- How the detector works, and what it still gets wrong: [notes/PHASE3_DETECTOR.md](notes/PHASE3_DETECTOR.md)
- Damage type, tip radius, surface and tip shape: [notes/PHASE4_SECONDARY.md](notes/PHASE4_SECONDARY.md)
- Which per-line signals react to the onset: [notes/PHASE2_SIGNALS.md](notes/PHASE2_SIGNALS.md)

## Results

The 50 validation scans (40 damaged, 10 clean), streamed line by line through the organizers'
harness and scored with their code. Thresholds were set on the training scans only.

| | Organizers' baseline | **Ours** |
| --- | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** |
| Median delay, lines | 184 | **2.5** |
| Mean delay, lines | 283.2 | **112.7** |
| Caught within 1 line (of 40) | 0 | **20** |
| False alarms on clean scans (of 10) | 1 | 1 |
| Damage type, macro-F1 | 0.25 | **0.78** |
| Tip radius error, nm | 11.4 | 11.6 |

![Share of damaged validation scans caught within N lines](results/figures/phase5_summary.png)

The detector needs about 2 ms per line on one CPU core when it runs alone. The "ms per line"
column in `results/metrics.md` is higher, because that run streams 10 scans in parallel and
includes the one-off reconstruction after the last line.

Known limits:

- **Slow blunting and faint changes are caught late.** Six of 40 damaged validation scans
  were missed, and one alarm came before the onset.
- **False alarms are at the 5% limit:** 2 of the 40 public clean scans raise an alarm.
- **Tip reconstruction only matches the organizers' baseline.**
- **The 90° rescan is not used,** because the detector interface offers no way to request it.

Full tables and figures:

- All detectors, train and validation: [results/metrics.md](results/metrics.md)
- Caught within N lines: [results/phase5_summary.md](results/phase5_summary.md)
- Delay versus false alarms: [results/phase3_tradeoff.md](results/phase3_tradeoff.md)
- Damage-type confusion matrices: [results/phase4_classification.md](results/phase4_classification.md)
- Radius and surface on simulated scans: [results/phase4_reconstruction.md](results/phase4_reconstruction.md)
- Blind tip reconstruction: [results/phase4_tip_reconstruction.md](results/phase4_tip_reconstruction.md)
- Why the alarm fired, one scan per class: `results/figures/phase3_alarm_examples.png`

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
.\py.cmd scripts\phase3_explain.py           # why the alarm fired, one scan per class -> results/figures/
.\py.cmd scripts\phase4_classification.py    # damage-type confusion matrices -> results/phase4_classification.md
.\py.cmd scripts\phase4_tip_reconstruction.py   # blind tip reconstruction before/after the alarm -> results/figures/
.\py.cmd scripts\phase4_reconstruction_eval.py  # radius and surface scored on simulated scans (about 8 min)
.\py.cmd scripts\train_event_classifier.py --name event_v1   # damage-type classifier (about 25 min on a GPU)
.\py.cmd scripts\make_sim_data.py --n 3000 --name train   # simulated training strips (about 18 min)
.\py.cmd scripts\train_cnn.py --name cnn_v2 --train train,trainx --holdout holdout,holdoutx --epochs 30   # about 70 min on a GPU
.\py.cmd scripts\eval_model_real.py cnn_v2   # quick offline check of a trained network on the real scans
.\py.cmd scripts\phase2_signals.py           # rank the per-line signals -> results/phase2_* (about 2 min)
.\py.cmd scripts\phase0_explore.py           # dataset facts + figures -> results/
```

## Layout

| Path | What |
| --- | --- |
| `evaluate.py` | Replays every scan line by line through each detector and scores it the official way |
| `src/tipdet/` | Our code (`detectors.py`: detectors, `model.py`: the two small networks, `reconstruct.py`: radius, surface and tip shape, `demo.py`: live demo, `scenes.py`: extra practice scenes, `features.py`: per-line signals, `evaluation.py`: streaming + scoring, `io.py`: data loading) |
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
  `tests/test_causality.py` fails if a detector's output changes when later lines are swapped out.
- **No leakage.** The networks are trained on simulated scans only. Thresholds are set on the
  training scans; validation is only used to report.
- **Blind-test ready.** Detectors never see `sample_source` / `sample_category`, because the
  grading set does not provide them.
- **Reproducible.** Fixed seeds, pinned environment, one command for every reported number.

Open questions for the organizers: [notes/QUESTIONS_FOR_SLACK.md](notes/QUESTIONS_FOR_SLACK.md)
