# SPM Tip Degradation Detection — ML for Microscopy Hackathon 3, Challenge 3.10

Online detection of AFM tip degradation: flag the onset as few scan lines as possible
after it happens, using only the lines scanned so far.

Status: Phase 3 in progress (spike detector done; learned model being improved).

- What the data is and how scoring works: [notes/DATA_FACTS.md](notes/DATA_FACTS.md)
- Current numbers: [results/metrics.md](results/metrics.md)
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
.\py.cmd evaluate.py                         # score every detector -> results/metrics.md (about 5 min)
.\py.cmd evaluate.py trace_retrace           # score just one
.\py.cmd -m unittest discover -s tests -v    # tests, including "no peeking at future lines"
.\py.cmd scripts\make_sim_data.py --n 3000 --name train   # simulated training strips (about 18 min)
.\py.cmd scripts\train_cnn.py --name cnn_v1    # train the small causal CNN (about 25 min on a GPU)
.\py.cmd scripts\eval_model_real.py cnn_v1     # quick offline check of a trained network on the real scans
.\py.cmd scripts\phase2_signals.py           # rank the per-line signals -> results/phase2_* (about 2 min)
.\py.cmd scripts\phase0_explore.py           # dataset facts + figures -> results/
.\py.cmd -m jupyterlab                       # notebooks
```

## Layout

| Path | What |
| --- | --- |
| `evaluate.py` | Replays every scan line by line through each detector and scores it the official way |
| `src/tipdet/` | Our code (`detectors.py`: detectors, `model.py`: causal CNN, `features.py`: per-line signals, `evaluation.py`: streaming + scoring, `io.py`: data loading) |
| `models/` | Trained network weights |
| `scripts/` | Entry points that reproduce results |
| `notes/` | What we learned, questions for the organizers |
| `results/` | Figures and metric tables |
| `tests/` | Tests, including the "no peeking at future lines" test |
| `data/` | Organizers' package (not in git) |

## Rules we hold ourselves to

- **Online only.** A detector sees one line at a time and decides with lines `0..y` only.
  `tests/test_causality.py` fails if a detector's output changes when later lines are swapped out.
- **No leakage.** Thresholds are set on train; validation is only used to report.
- **Blind-test ready.** Detectors never see `sample_source` / `sample_category`, because the
  grading set does not provide them.
