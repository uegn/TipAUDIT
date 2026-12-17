# TipAUDIT: catching AFM tip damage within a few scan lines

**Challenge 3.10, SPM Tip Degradation Detection · ML for Microscopy Hackathon 3 · December 2026**

Team: Giang Vũ, Minh Phạm, Duy Nguyễn · Code: https://github.com/uegn/TipAUDIT

## Problem

An AFM builds its image one scan line at a time. If the tip blunts, fractures, grows a second
apex or picks up debris part-way through, every later line is distorted, and the operator
usually finds out only when the image is finished. The task is to raise an alarm **online**:
at line *t* the detector may use lines 0 to *t* only, and it is scored by how many lines pass
between the true onset and the alarm. An alarm before the onset counts like a miss, and at most
5% of clean scans may raise one. Secondary tasks are naming the damage type and reconstructing
the tip after the onset.

## Approach

Our detector watches every new line with two alarms and fires when either one does.

1. **Spike alarm (statistics, no training).** The sample changes smoothly from one line to
   the next, and a changed tip can only *add* height. The alarm measures how far the new line
   jumps above its two neighbours, ignores jumps that also go down (a real edge of the sample
   does both), and compares the result with the largest jump seen earlier in the same scan.
   It fires on the line after an abrupt change and costs 0.3 ms per line.
2. **Network alarm (small causal CNN).** A 59,000-parameter network looks at the last 33
   lines and reacts to the blurred or doubled look that slow blunting and weak changes
   produce. It was trained only on 4,500 strips we generated with the organizers' simulator,
   never on the public scans. It must stay suspicious for 3 lines in a row before it fires.
3. **Each scan is its own control.** Damage cannot start in the first 10% of a scan. Whatever
   suspicion the network shows there is subtracted from its later scores, which removes false
   alarms on samples that simply look blunt, such as real DNA images.

Both thresholds are set on the 150 training scans only, so that the two alarms together stay
within the allowed false-alarm budget. For every line the detector keeps both pieces of
evidence, so each alarm can be traced to the line and the signal that caused it (figure 2).

After the alarm, a second small network reads the 224 lines around it and names the damage
type. After the scan, a simple curve (sharp, then a ramp or step, then constant) is fitted to
the network's per-line radius guesses, and the image is levelled and corrected for that tip.
We also implemented Villarrubia's blind tip reconstruction to compare the tip shape before
and after the alarm.

## Results

All numbers come from streaming the 50 validation scans (40 damaged, 10 clean) line by line
through the organizers' own harness and scoring code.

| | Organizers' baseline | **Ours** | Best possible* |
| --- | ---: | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** | 39 |
| Median delay, lines | 184 | **2.5** | 0 |
| Mean delay, lines | 283.2 | **112.7** | 22.0 |
| Caught within 1 line (of 40) | 0 | **20** | n/a |
| False alarms on clean scans (of 10) | 1 | 1 | 0 |
| Damage type, macro-F1 | 0.25 | **0.78** | n/a |
| Tip radius error, nm (blunting and fracture) | 11.4 | 11.6 | n/a |

\* An alarm on the first line where the change is visible at all, computed from the labels.

![Share of damaged validation scans caught within N lines](../results/figures/phase5_summary.png)

*Figure 1. Left: share of the 40 damaged validation scans caught within N lines of the true
onset. Right: scans caught per damage type.*

- **Abrupt damage is caught on the next line.** The median delay is 1 line for fractures and
  debris and 2.5 lines for double tips.
- **Slow blunting is caught, but later:** 9 of 10 scans, median 88 lines.
- **The two alarms complement each other.** The spike alarm alone catches 20 scans, the
  network alone 30, both together 33.
- **It runs in real time:** about 2 ms per line on one CPU core, while a scan line takes
  hundreds of milliseconds to acquire.

![Why the alarm fired](../results/figures/phase3_alarm_examples.png)

*Figure 2. Why the alarm fired, one validation scan per class: the image with the true onset
and our alarm (left), and both pieces of evidence per line (right).*

## Limits

- **Slow blunting and faint changes remain the hard cases.** Six blunting scans were caught
  69 to 342 lines late, and changes under 3 nm on thin fibers at 5 nm per pixel are caught
  late or missed. Six of 40 damaged scans were missed and one alarm came early.
- **False alarms are at the limit, not below it.** Two of the 40 public clean scans raise an
  alarm, exactly 5%.
- **Tip reconstruction only matches the baseline.** Our radius and surface estimates are on
  par with the organizers' baseline, not better. The blind tip reconstruction recovers
  blunted, fractured and debris-covered tips on bead samples but, as expected for the method,
  learns nothing from gratings and pores.
- **Validation is not a fully untouched test.** All constants were fitted on training scans,
  but we compared design variants on validation numbers.
- **The 90° rescan is not used,** because the detector interface offers no way to request it.

## Reproduce

`.\scripts\reproduce.ps1` regenerates every number and figure (about 25 minutes);
`notebooks/demo.ipynb` streams single scans and shows the alarm firing live. Details are in
the repository README and `notes/`.
