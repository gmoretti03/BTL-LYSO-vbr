"""Recover the bar spectra of fig. 2 from the lab plots (spectrum_DM04_chip1_bar01_*.png).

The raw histograms (histos.root) are not on this machine. The black "bar" line of the
lab plots is drawn with a constant 4-pixel width, so the content of each of the 256 bins
can be read back with a precision of about half a pixel (1.5 counts at 2.5 V, 0.9 counts
at 2.9 V). Bins hidden by the fit curves or by the peak marker are constrained by the
visible part of the line. The result is written to spectra.json: replace that file with
the original bin contents as soon as histos.root is available.

Usage:  python digitise_spectra.py
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, uniform_filter

HERE = Path(__file__).resolve().parent
N_BINS, ADC_MAX, LINE_PX = 256, 1024, 4
X0, PX_PER_BIN = 120, 744 / 256        # left edge of the axes frame, bin width
ROW_ZERO, ROW_TOP, ROW_BOTTOM = 641.0, 87, 640  # row of "0 counts", drawing area

# label: (file, V_OV, reference tick in counts, its row, entries printed in the legend)
PLOTS = {
    "2.5": ("spectrum_DM04_chip1_bar01_25.png", 1600, 107.0, 93389),
    "2.9": ("spectrum_DM04_chip1_bar01_29.png", 1000, 96.0, 81111),
}


def masks(path):
    """Pixels of the black line, and pixels where another curve may hide it."""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    black = (r < 60) & (g < 60) & (b < 60)
    green = (r < 110) & (g > 80) & (b < 110) & (g - r > 60)
    orange = (r > 180) & (g > 110) & (g < 220) & (b < 140) & (r - b > 90)
    hidden = binary_dilation(green | orange)
    red = (r > 200) & (g < 60) & (b < 60)
    ys, xs = np.nonzero(uniform_filter(red.astype(float), 7) > 0.95)
    yy, xx = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    hidden |= (yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2 <= 9**2
    return black, hidden


def digitise(path, counts_ref, row_ref):
    """Row of the line in each bin: the sequence that best reproduces the pixels.

    Two pixel columns around each bin edge only show the vertical stroke that joins two
    neighbouring bins; its ends give the two contents. The sequence of contents that
    agrees with all the strokes is found by dynamic programming.
    """
    black, hidden = masks(path)
    edges = np.round(X0 + PX_PER_BIN * np.arange(N_BINS + 1)).astype(int)
    first = np.arange(ROW_TOP - 6, ROW_BOTTOM - 1)
    height = ROW_BOTTOM - ROW_TOP
    lo = np.clip(np.minimum.outer(first, first) - ROW_TOP, 0, height)
    hi = np.clip(np.maximum.outer(first, first) + LINE_PX - ROW_TOP, 0, height)
    score, back = np.zeros(len(first)), []
    for i in range(1, N_BINS):
        cols = slice(edges[i] - 1, edges[i] + 1)
        seen = ~hidden[ROW_TOP:ROW_BOTTOM, cols]
        line = (black[ROW_TOP:ROW_BOTTOM, cols] & seen).sum(1)
        empty = (~black[ROW_TOP:ROW_BOTTOM, cols] & seen).sum(1)
        gain = np.r_[0, np.cumsum(empty - line)]
        total = score[:, None] + gain[hi] - gain[lo]
        best = total.argmin(0)
        back.append(best)
        score = total[best, np.arange(len(first))]
    path_idx = [int(score.argmin())]
    for best in back[::-1]:
        path_idx.append(int(best[path_idx[-1]]))
    rows = first[np.array(path_idx[::-1])]
    counts = (ROW_ZERO - (rows + 0.5 + LINE_PX / 2)) * counts_ref / (ROW_ZERO - row_ref)
    return np.where(rows < ROW_TOP, np.nan, np.clip(counts, 0, None))


def main():
    out = {"adc_per_bin": ADC_MAX / N_BINS, "spectra": {}}
    for label, (name, counts_ref, row_ref, entries) in PLOTS.items():
        counts = digitise(HERE / name, counts_ref, row_ref)
        clipped = int(np.isnan(counts).sum())
        print(f"V_OV = {label} V: sum = {np.nansum(counts):.0f} (legend: {entries}), "
              f"{clipped} bins above the plotted range")
        out["spectra"][label] = [None if np.isnan(c) else round(float(c), 1) for c in counts]
    (HERE / "spectra.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
