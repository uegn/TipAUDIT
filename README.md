# SPM Tip Degradation Detection — ML for Microscopy Hackathon 3, Challenge 3.10

Online detection of AFM tip degradation: flag the onset as few scan lines as possible
after it happens, using only the lines scanned so far.

Status: Phase 4 done. On the 50 validation scans our combined detector catches 33 of 40 damaged
scans with a median delay of 2.5 lines and a mean of 112.7 (organizers' baseline: 16 of 40, 184
and 283.2), and names the damage type with macro-F1 0.78 (baseline 0.25).

- What the data is and how scoring works: [notes/DATA_FACTS.md](notes/DATA_FACTS.md)
- Current numbers: [results/metrics.md](results/metrics.md)
- How the detector works and what it still gets wrong: [notes/PHASE3_DETECTOR.md](notes/PHASE3_DETECTOR.md)
- Damage type, tip radius, surface and tip shape: [notes/PHASE4_SECONDARY.md](notes/PHASE4_SECONDARY.md)
- Which signals react to the onset: [notes/PHASE2_SIGNALS.md](notes/PHASE2_SIGNALS.md)
- Open questions for the organizers: [notes/QUESTIONS_FOR_SLACK.md](notes/QUESTIONS_FOR_SLACK.md)

## Setup (Windows, once per computer)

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

## Running things

Always run Python through `py.cmd` from the repo root, so everyone uses the same environment:

```powershell
.\scripts\reproduce.ps1                      # every reported number and figure, with the committed weights (about 25 min)
.\scripts\reproduce.ps1 -Retrain             # same, but also regenerates the simulated data and retrains (about 2.5 h, GPU)
```

Individual steps:

```powershell
.\py.cmd evaluate.py                         # score every detector -> results/metrics.md (about 12 min)
.\py.cmd evaluate.py combined                # score just one
.\py.cmd -m unittest discover -s tests -v    # tests, including "no peeking at future lines"
.\py.cmd scripts\calibrate_combined.py cnn_v2   # thresholds from the training scans -> models/combined.json
.\py.cmd scripts\phase3_tradeoff.py          # latency versus false alarms -> results/phase3_tradeoff.*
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
.\py.cmd -m jupyterlab                       # notebooks
```

## Layout

| Path | What |
| --- | --- |
| `evaluate.py` | Replays every scan line by line through each detector and scores it the official way |
| `src/tipdet/` | Our code (`detectors.py`: detectors, `model.py`: the two small networks, `reconstruct.py`: radius, surface and tip shape, `scenes.py`: extra practice scenes, `features.py`: per-line signals, `evaluation.py`: streaming + scoring, `io.py`: data loading) |
| `models/` | Trained network weights and the detector's thresholds (`combined.json`) |
| `scripts/` | Entry points that reproduce results |
| `notes/` | What we learned, questions for the organizers |
| `results/` | Figures and metric tables |
| `tests/` | Tests: "no peeking at future lines" and the reconstruction code |
| `data/` | Organizers' package (not in git) |

## Rules we hold ourselves to

- **Online only.** A detector sees one line at a time and decides with lines `0..y` only.
  `tests/test_causality.py` fails if a detector's output changes when later lines are swapped out.
- **No leakage.** The network is trained on simulated scans only. Thresholds are set on train;
  validation is only used to report.
- **Blind-test ready.** Detectors never see `sample_source` / `sample_category`, because the
  grading set does not provide them.
