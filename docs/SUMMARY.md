# TipAUDIT: catching AFM tip damage within a few scan lines

**Challenge 3.10, SPM Tip Degradation Detection · ML for Microscopy Hackathon 3 · December 2026**

Team: Giang Vũ, Minh Phạm, Duy Nguyễn (The Ohio State University)

Code: https://github.com/uegn/TipAUDIT · Blind test, interactive: https://uegn.github.io/TipAUDIT/

TipAUDIT stands for **Tip** **AU**to **D**etection and **I**dentifying **T**ool. It watches an
AFM scan while it is being acquired, raises an alarm on the line where the tip gets damaged,
and names the kind of damage.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/demo_live_val_007_dark.gif">
  <img src="../results/figures/demo_live_val_007.gif" alt="Live demo of the validation scan scan_val_007: debris pickup at line 318, alarm at line 319, damage type named as debris pickup">
</picture>

*Figure 1. One validation scan streamed line by line: the image so far, the evidence from both
checks, and the damage type once the alarm is up.*

## Problem

An AFM builds its image one scan line at a time. If the tip blunts, fractures, grows a second
apex or picks up debris part-way through, every later line is distorted, and the operator
usually finds out only when the image is finished. The task is to raise an alarm **online**:
at line *t* the detector may use lines 0 to *t* only, and it is scored by how many lines pass
between the true onset and the alarm. An alarm before the onset counts like a miss, and at most
5% of clean scans may raise one. Secondary tasks are naming the damage type and estimating
the tip and the true surface after the onset.

## Approach

A physics-based spike check and two small convolutional networks handle each scan in four
phases. Phases 1 and 2 decide when the alarm is raised; phases 3 and 4 add information after it.

1. **Learn the sample's baseline (first 10% of lines).** Damage cannot start there, so these
   lines show what a healthy tip sees on this sample. Whatever suspicion the network shows on
   them is subtracted from its later scores. Each scan is its own control.
2. **Detect (every new line).** Two checks run after each line, and either one can raise the
   alarm.
   - **Spike check, no training.** A surface changes smoothly from line to line, and a larger
     tip can only add height. A one-line upward jump far above any earlier jump in the same
     scan therefore points to the tip, not the sample. It fires on the line after an abrupt
     change.
   - **TipNet, a causal CNN with 59,000 parameters.** It reads the newest line and the 32
     before it and reacts to the blur that slow blunting and weak changes produce. It must
     stay above its threshold for three lines. It was trained on 4,500 strips we generated
     with the organizers' simulator, never on the public scans.
3. **Classify (after the alarm).** **EventNet** (266,000 parameters) reads 224 lines around
   the alarm and names the damage type. The alarm line is not revised.
4. **Estimate the tip and the surface (after the last line).** This is our attempt at the
   reconstruction task. One simple curve is fitted to TipNet's per-line radius guesses, and
   the flattened image is eroded with that tip (Villarrubia's surface reconstruction).

Both alarm thresholds are set jointly on the 150 training scans, so that the two checks
together stay within the false-alarm limit. The detector keeps both pieces of evidence for
every line, so each alarm can be traced to the line and the check that caused it (figures 1
and 2).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/method_phase2_detect_val_007_dark.gif">
  <img src="../results/figures/method_phase2_detect_val_007.gif" alt="Phase 2 on scan_val_007: TipNet's layer activations and damage score next to the spike check's height jump, joined by an OR gate that raises the alarm at line 319">
</picture>

*Figure 2. Phase 2 on the same scan: TipNet and the spike check run after every line, and
either one raises the alarm. Here the spike check fires at line 319, one line after the
debris pickup.*

## Results

All numbers come from streaming the 50 public validation scans (40 damaged, 10 clean) line by
line through the organizers' own harness and scoring code.

| | Organizers' baseline | **Ours** | Best possible* |
| --- | ---: | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** | 39 |
| Median delay, lines | 184 | **2.5** | 0 |
| Mean delay, lines | 283.2 | **112.7** | 22.0 |
| Caught on the onset line or the next (of 40) | 0 | **20** | n/a |
| Clean scans with a false alarm (of 10) | 1 | 1 | 0 |
| Damage type, macro-F1 | 0.25 | **0.78** | n/a |
| Tip radius error, nm (blunting and fracture) | 11.4 | 11.6 | n/a |

\* An alarm on the first line where the change is visible at all, computed from the labels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/results_validation_dark.gif">
  <img src="../results/figures/results_validation.gif" alt="All 50 validation scans in one row per true class, each framed by how the detector did, next to a bar chart of damaged scans caught per type for our detector and the organizers' baseline">
</picture>

*Figure 3. Left: every validation scan, one row per true class, framed by outcome. Right:
damaged scans caught per type, ours next to the organizers' baseline.*

- **Abrupt damage is caught on the next line.** The median delay is 1 line for fractures and
  debris and 2.5 lines for double tips.
- **Slow blunting is caught, but later:** 9 of 10 scans, median 88 lines.
- **The two checks complement each other.** The spike check alone catches 20 scans, TipNet
  alone 30, both together 33.
- **It runs in real time:** about 2 ms per line on one CPU core, while a line takes 0.4 to 1 s
  to scan.

**Blind test.** We ran the same detector, with the threshold fixed beforehand, on the
organizers' 50 blinded scans and submitted `predictions.csv`. It flags 40 scans as damaged
and 10 as clean. We cannot score this file ourselves. Every blinded scan can be replayed line
by line on the [interactive page](https://uegn.github.io/TipAUDIT/).

## What is new

- **Each scan calibrates itself.** The first 10% of lines serve as a per-sample baseline.
  This removes false alarms on surfaces that simply look blunt, such as dense DNA networks,
  without any knowledge of the sample type.
- **A physical rule next to a network.** The spike check uses one property of tip dilation,
  that a changed tip can only add height. It needs no training, answers one line after an
  abrupt change, and its decision can be read off a single number.
- **Trained on simulation only.** Neither network saw a public scan during training, so the
  validation numbers measure transfer to scans the model was not fitted to.
- **A failure analysis that separates causes.** For gradual blunting we split the delay into
  the lines where nothing is measurable yet, the lines where evidence builds up, and the three
  lines we add on purpose. Only the middle part is the detector's to improve.

## Why it matters for SPM

We tested on simulated AFM topography only, so the points below are what the method would
enable on an instrument, not results we measured there.

- **Stop the scan in time.** SPM is slow: a 1024-line image takes 7 to 17 minutes at the line
  rates used here, and far longer in many experiments. Across the 40 damaged validation
  scans, 17,168 lines were scanned with a damaged tip. Stopping at our alarm would have
  spared 12,661 of them (74%).
- **Close the loop in automated SPM.** An alarm with a named damage type is the trigger an
  automation routine needs: pause the scan, then exchange the tip, or condition it in place
  (tip forming by pulsing or controlled indentation in STM and nc-AFM), and resume. At
  2 ms per line on a CPU the check fits inside any line time.
- **Protect expensive measurement time.** Low-temperature systems at 5 K or 78 K consume
  liquid helium or nitrogen, and their hold time limits how long one experiment can run.
  Delicate or irreplaceable samples also suffer when a damaged tip keeps scanning. Every
  wasted line costs more there than on a benchtop AFM.
- **Keep the data that is still good.** The alarm line splits an image into lines taken with
  the healthy tip, which stay valid, and lines taken after the damage. Where the damage is a
  simple blunter apex, the later lines can be partly corrected: on a grating whose tip
  fractures, a trench recorded 28 nm wide is restored to 56 nm, close to the 54 nm the sharp
  tip recorded. This part is the least mature (see limits).
- **Tip-health metadata for autonomous experiments and ML.** A per-line flag and radius
  estimate stored with each image let an autonomous workflow, or someone assembling a
  training set, exclude or down-weight lines from a damaged tip.
- **Unattended and less experienced operation.** Recognizing a tip change takes practice.
  An alarm that explains itself supports overnight runs and newer users.

## Limits

- **Gradual blunting is caught late.** The median delay is 88 lines. Part of it cannot be
  avoided, because the change first becomes measurable a median of 16 lines after the onset
  (figure 4).
- **Weak changes are missed.** Six of 40 damaged scans were missed and one alarm came early.
  Three of the missed scans are double tips with faint ghost copies, and changes under 3 nm
  on thin fibers at 5 nm per pixel are caught late or missed.
- **False alarms are at the limit, not below it.** Two of the 40 public clean scans raise an
  alarm, exactly 5%.
- **Tip and surface estimates only match the baseline.** A single radius describes a blunted
  or fractured tip, not a double tip or debris, whose ghost copies stay in the image.
- **Validation is not a fully untouched test.** All constants were fitted on training scans,
  but we compared design variants on validation numbers.
- **Simulated data, and no 90° rescan.** Nothing was run on a real instrument, and the
  detector interface offers no way to request the perpendicular scan.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/blunting_delay_dark.png">
  <img src="../results/figures/blunting_delay.png" alt="Left: median alarm delay per damage type, 88 lines for gradual blunting against 1 to 2.5 for the others. Right: the ten gradual-blunting validation scans from onset to alarm, each with the line where the change first becomes measurable">
</picture>

*Figure 4. Gradual blunting is the slow case. Each bar is one blunting scan from the true
onset to our alarm; the short vertical mark is the line where the change first becomes
measurable.*

## Reproduce

`.\scripts\reproduce.ps1` regenerates every number and figure (about 25 minutes).
`notebooks/demo.ipynb` streams single scans and shows the alarm firing live. Details, the
phase-by-phase animations and the full failure analysis are in the repository README.
