"""Trivial causal baselines: numbers to beat, not serious detectors.

Each one reduces the incoming line to ONE number (a "health signal"), then asks how
unusual that number is compared with the earlier lines of the same scan.

Every detector follows the organizers' protocol:

    detector = Detector(scan_info)
    p_deg, class_probs = detector.step(y, row_trace, row_retrace)   # y = 0, 1, 2, ...

and only ever uses the lines it has been handed so far.
"""

from collections import deque

import numpy as np

N_CLASSES = 5
EPS = 1e-6


def even_class_probs(p_deg):
    """p(clean) = 1 - p_deg; the rest split evenly over the four damage classes."""
    probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
    probs[0] = 1.0 - p_deg
    return probs


def first_possible_onset(n_lines):
    """The organizers draw the onset strictly between 10 % and 90 % of the scan
    (lines 103-921 of 1024), so no alarm can be right before this line."""
    return int(0.1 * n_lines) + 1


class RunningZDetector:
    """p_deg from a robust z-score of one per-line feature against its own past.

    feature(y) -> short median over the last `smooth` lines -> compared with the
    median and spread (MAD) of all feature values older than `guard` lines.
    p_deg = z / (z + z_half), so p_deg = 0.5 when the feature is z_half spreads away.

    Subclasses implement feature(row_trace, row_retrace) -> float.
    """

    smooth = 5      # lines in the short-term median (rejects single-line glitches)
    guard = 10      # most recent lines kept out of the reference
    warmup = 60     # reference lines needed before any score
    z_half = 10.0   # z-score mapped to p_deg = 0.5
    two_sided = True

    def __init__(self, scan_info):
        self.start = first_possible_onset(int(scan_info.get("n_lines", 1024)))
        self.values = []                       # feature per line, in order
        self.recent = deque(maxlen=self.smooth)
        self.z = []                            # kept for plots and explanations

    def feature(self, row_trace, row_retrace):
        raise NotImplementedError

    def step(self, y, row_trace, row_retrace):
        if y != len(self.values):
            raise ValueError("lines must arrive in order, starting at 0")
        value = float(self.feature(np.asarray(row_trace, dtype=np.float64),
                                   np.asarray(row_retrace, dtype=np.float64)))
        self.values.append(value)
        self.recent.append(value)
        z = 0.0
        reference = self.values[:max(y + 1 - self.guard, 0)]
        if y >= self.start and len(reference) >= self.warmup:
            centre = np.median(reference)
            spread = 1.4826 * np.median(np.abs(np.asarray(reference) - centre)) + EPS
            z = (np.median(self.recent) - centre) / spread
            z = abs(z) if self.two_sided else max(z, 0.0)
        self.z.append(float(z))
        p_deg = float(z / (z + self.z_half))
        return p_deg, even_class_probs(p_deg)


class TraceRetraceDetector(RunningZDetector):
    """Signal: how much trace and retrace disagree on this line (log rms, nm)."""

    def feature(self, row_trace, row_retrace):
        difference = row_trace - row_retrace
        difference = difference - np.median(difference)
        return np.log(np.sqrt(np.mean(difference ** 2)) + EPS)


class SharpnessDetector(RunningZDetector):
    """Signal: steepest slopes on this line (log of the 99th percentile of
    |height step between neighbouring pixels|). A blunt tip rounds edges off."""

    def feature(self, row_trace, row_retrace):
        line = 0.5 * (row_trace + row_retrace)
        return np.log(np.percentile(np.abs(np.diff(line)), 99.0) + EPS)


class LineChangeDetector(RunningZDetector):
    """Signal: how much this line differs from the previous one (log rms, nm),
    after removing the height offset between them."""

    def __init__(self, scan_info):
        super().__init__(scan_info)
        self.previous = None

    def feature(self, row_trace, row_retrace):
        line = 0.5 * (row_trace + row_retrace)
        if self.previous is None:
            self.previous = line
            return np.log(EPS)
        change = line - self.previous
        self.previous = line
        change = change - np.median(change)
        return np.log(np.sqrt(np.mean(change ** 2)) + EPS)


class AlwaysAtLineDetector:
    """Blind guess: raise the alarm at a fixed line whatever the data says.
    Shows what the penalty rules alone give you (and why FAR must be checked)."""

    line = 512

    def __init__(self, scan_info):
        pass

    def step(self, y, row_trace, row_retrace):
        p_deg = 1.0 if y >= self.line else 0.0
        return p_deg, even_class_probs(p_deg)
