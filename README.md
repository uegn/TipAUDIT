# SPM Tip Degradation Detection — ML for Microscopy Hackathon 3, Challenge 3.10

Online detection of AFM tip degradation: flag the onset as few scan lines as possible
after it happens, using only the lines scanned so far.

Status: Phase 0 (understanding the data). See [notes/DATA_FACTS.md](notes/DATA_FACTS.md).

## Setup (Windows, once per computer)

1. Clone this repo and open it in VS Code.
2. In a PowerShell terminal at the repo root:

   ```powershell
   .\scripts\setup_data.ps1
   ```

   This downloads the organizers' package (1.68 GB) into `data/`, checks its SHA-256,
   unzips it and builds their pinned Python 3.12.16 environment. `data/` is not in git.
3. In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → **Enter interpreter path** →
   `data\challenge_3_10\.afm-runtime\afm-challenge-310\python.exe`

If PowerShell refuses to run the script, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Running things

Always run Python through `py.cmd` from the repo root, so everyone uses the same environment:

```powershell
.\py.cmd scripts\phase0_explore.py     # dataset facts + figures -> results/
.\py.cmd -m jupyterlab                 # notebooks
```

## Layout

| Path | What |
| --- | --- |
| `src/tipdet/` | Our code |
| `scripts/` | Entry points that reproduce results |
| `notes/` | What we learned, questions for the organizers |
| `results/` | Figures and metric tables |
| `tests/` | Tests, including the "no peeking at future lines" test |
| `data/` | Organizers' package (not in git) |
