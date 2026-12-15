# Questions for the organizers (Challenge 3.10)

Copy-paste ready. Most important first.

1. **90° perpendicular scan.** The detector API is `step(y, row_trace, row_retrace)` and the
   `.afmr` streamer has no call to request a perpendicular scan; all practice scans have
   `scan_angle_deg = 0`. Can a detector request a 90° scan during grading? If yes, how, and does
   it cost anything (lines, time)? Or is `rescan_perpendicular` only for our own simulator-based
   development?

2. **Blind-test package.** The README mentions `challenge_3_10_participants_blind_test.zip` and
   `BLIND_TEST_README.md`, which are not in the gated-only zip. Where and when do we get it, and
   how do we submit `predictions.csv`?

3. **Threshold and false alarms on the blind test.** `blind_submit.py` takes `--tau` from us. Is
   FAR ≤ 5 % checked on the hidden clean scans? What happens to a submission that exceeds it —
   excluded from the latency ranking, or just reported alongside?

4. **Ranking.** Latency is reported as mean and median. Which one decides the ranking (or how are
   they combined), and how do the secondary criteria (macro-F1, reconstruction) enter?

5. **Reconstruction.** `predictions.csv` has no columns for tip radius or surface, and the
   gated-only package has no `true_surface` / `tip_radius_per_line` arrays. How is the
   reconstruction criterion graded for participants — from our write-up, or is there another
   submission format?

6. **Extra training data.** May we train on additional scans we generate with the provided
   simulator (`code/simulator/`)? The quickstart notebook suggests yes; please confirm.
