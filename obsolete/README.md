# Archived material

These files are not used by the detector, tests, submission or interactive replay.

- [Figures and slides](results/figures/) include the original combined dashboard,
  the old limitations charts, a Phase 4 close-up of scan 023 and early diagrams.
  The current figures are in [results/figures](../results/figures/).
- [Organizer questions](notes/QUESTIONS_FOR_SLACK.md) were drafted before the blind test.
- The reference photograph and slide XML are presentation working files.

## Practice-scan gallery

The [archive/scan-images tag](https://github.com/uegn/TipAUDIT/tree/archive/scan-images)
preserves the [gallery](https://github.com/uegn/TipAUDIT/tree/ab53c69edf32e360c9727152e2a47a9be8e72ba7/scan_images),
its exporter and the early demo variants without adding the full image set to the working tree.
To export that snapshot from the repository root:

```sh
git archive --format=zip --prefix=scan-images/ --output=obsolete/scan-images.zip archive/scan-images
```
