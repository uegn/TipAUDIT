# Scan images (viewing aid)

Every practice scan of Challenge 3.10 as a PNG: 150 training scans in `train/`, 50 validation
scans in `val/`, sorted into one folder per damage class. Made by
`.\py.cmd scripts\export_scan_images.py`.

- Each PNG shows the trace (left) and retrace (right) at half resolution, each line levelled
  by its median. The blue ticks in the margins mark the true onset line from the label.
- `overview_<split>_<class>.png` shows all scans of one class at a glance (trace only).
- The grading scans are not here: the organizers have not released them.

## How our detector did on the validation scans

- `overview_val_detection.png` groups all 50 validation scans by outcome.
- `VALIDATION_DETECTION.md` lists every validation scan with its true onset, our alarm line,
  the delay and the damage type we named.
- Each validation PNG has a coloured frame and a second header line:
  - **green:** detected, alarm within 10 lines of the onset
  - **orange:** hard case, caught more than 10 lines late
  - **red:** hard case: missed, alarm before the onset, or a false alarm on a clean scan
  - **grey:** clean scan, correctly no alarm
- Violet ticks in the margins mark our alarm line, next to the blue ticks for the true onset.

Outcomes come from the saved evaluation run of our main detector (`CombinedDetector`, official
threshold), so they match `results/metrics.md` on `main`.

These images are only for looking at the data. Nothing here is used by the detector.

Data source: the organizers' Challenge 3.10 participant package. Some scans are derived from
the afMLevel dataset (Heath-AFM-Lab/afMLevel-data, CC BY 4.0, doi:10.57967/hf/11026); the full
attribution is in `data/release/attribution.json` of that package.
