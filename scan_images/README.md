# Scan images (viewing aid)

Every practice scan of Challenge 3.10 as a PNG: 150 training scans in `train/`, 50 validation
scans in `val/`, sorted into one folder per damage class. Made by
`.\py.cmd scripts\export_scan_images.py`.

- Each PNG shows the trace (left) and retrace (right) at half resolution, each line levelled
  by its median. The blue ticks in the margins mark the true onset line from the label.
- `overview_<split>_<class>.png` shows all scans of one class at a glance (trace only).
- The grading scans are not here: the organizers have not released them.

These images are only for looking at the data. Nothing here is used by the detector.

Data source: the organizers' Challenge 3.10 participant package. Some scans are derived from
the afMLevel dataset (Heath-AFM-Lab/afMLevel-data, CC BY 4.0, doi:10.57967/hf/11026); the full
attribution is in `data/release/attribution.json` of that package.
