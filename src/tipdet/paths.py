"""Where things live. Import this first: it puts the organizers' code on sys.path."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The organizers' unzipped package. Override with the TIPDET_DATA environment variable.
CHALLENGE = Path(os.environ.get("TIPDET_DATA", REPO / "data" / "challenge_3_10"))
RESULTS = REPO / "results"
FIGURES = RESULTS / "figures"

if not (CHALLENGE / "code" / "evaluation").is_dir():
    raise FileNotFoundError(
        f"Organizer package not found at {CHALLENGE}. See README.md, section 'Setup'.")
if str(CHALLENGE / "code") not in sys.path:
    sys.path.insert(0, str(CHALLENGE / "code"))
