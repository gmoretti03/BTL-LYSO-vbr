"""Figures of the Nuovo Cimento C paper, from the July 2026 re-analysis shown at SIF.

The fits are not redone here: the functions of code/ov_analysis/tofhir_ov.py are imported,
so the numbers are the same as in the slides. The lab data are not in this repository;
BTL_DATA must point to the TRAY3_RU0 folder.

Usage:  python make_figures.py        (writes figN.eps and figN.pdf next to this file)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "code" / "ov_analysis"))
import tofhir_ov as ana  # noqa: E402
from plot_style import COLOR_A, COLOR_B, COLOR_DIFF, cms_label, use_cms_style  # noqa: E402

DATA = Path(os.environ.get(
    "BTL_DATA", Path.home() / "Work/UNIMIB/CMS_BTL/bachelor/code/TRAY3_RU0"))
ana.OV_DIR = DATA / "OV_TRAY3_RU0"
ana.IV_FILE = DATA / "IV_TRAY3_RU0" / "vbr_dm.json"
ana.STRUCT_FILE = DATA / "T3R0_struct.json"
IV_SCANS = DATA / "IV_TRAY3_RU0" / "iv_scans.json"
SPECTRA = HERE / "src" / "spectra.json"

FULL_WIDTH = 4.92  # inches; the text of the journal is 13.5 cm wide, so LaTeX enlarges the figures by 8%
DARK = "0.15"

# The SIF style, scaled from the slides to a 6 cm wide panel. EPS has no transparency:
# only opaque colours are used, and curves also differ in marker or line style because
# the journal is printed in black and white.
PAPER_STYLE = {
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8, "axes.linewidth": 0.7, "lines.linewidth": 1.0,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.labelpad": 2.5,
    "legend.handlelength": 1.6, "legend.borderpad": 0.3, "legend.labelspacing": 0.35,
    "legend.handletextpad": 0.5,
    "mathtext.default": "it",  # variables in italics, as in the text
}
MARK_A = dict(fmt="o", color=COLOR_A, markersize=3, elinewidth=0.7, linestyle="none")
MARK_B = dict(fmt="s", color=COLOR_B, markersize=3, elinewidth=0.7, linestyle="none",
              markerfacecolor="white", markeredgewidth=0.8)


def panels(height=2.25, **kwargs):
    fig, axs = plt.subplots(1, 2, figsize=(FULL_WIDTH, height), layout="constrained", **kwargs)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.05)
    return fig, axs


def label(ax, shift=0.0):
    """The label of the SIF plots; shift moves it to the right (in axes units)."""
    for text in cms_label(ax, loc=2, fontsize=(9.5, 7.5, 7, 7)):
        if text is not None and shift:
            text.set_x(text.get_position()[0] + shift)


def save(fig, name):
    """EPS for the journal, and the same drawing in PDF for tectonic."""
    eps, pdf = HERE / f"{name}.eps", HERE / f"{name}.pdf"
    fig.savefig(eps, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dEPSCrop", "-sDEVICE=pdfwrite",
                    "-dAutoRotatePages=/None", f"-sOutputFile={pdf}", str(eps)], check=True)


def gauss(x, a, mu, sigma):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def iv_curve(scans, dm, chip, array):
    steps = sorted(scans, key=int)
    v = np.array([scans[s]["v"][dm][chip][array] for s in steps])
    i = np.array([scans[s]["currents"][dm][chip][array] for s in steps])
    order = np.argsort(v)
    return v[order], i[order]


def fig_iv(dm="5", chip="0", half_window=0.3):
    """IV curves of the two arrays of a sensor module, and their logarithmic derivative."""
    scans = json.load(open(IV_SCANS))
    lab = json.load(open(ana.IV_FILE))[dm][chip]
    fig, (left, right) = panels()
    for array, mark, line in (("A", MARK_A, "-"), ("B", MARK_B, "--")):
        v, i = iv_curve(scans, dm, chip, array)
        left.errorbar(v, i, label=f"array {array}", **mark)
        mid, slope = (v[1:] + v[:-1]) / 2, np.diff(np.log(i)) / np.diff(v)
        right.errorbar(mid, slope, **mark)
        top = mid[slope.argmax()]
        near = np.abs(mid - top) <= half_window
        par, _ = curve_fit(gauss, mid[near], slope[near], p0=[slope.max(), top, 0.2])
        x = np.linspace(top - half_window, top + half_window, 100)
        right.plot(x, gauss(x, *par), line, color=mark["color"], linewidth=1.2, zorder=3,
                   label=rf"fit {array}: $V_\mathrm{{BR}}$ = {par[1]:.2f} V")
        print(f"fig1 array {array}: V_BR = {par[1]:.3f} V (lab value {lab[array]:.3f} V)")
    left.set_yscale("log")
    left.set_ylim(0.08, 300)
    left.set_xlabel(r"$V_\mathrm{bias}$ [V]")
    left.set_ylabel(r"$I$ [mA]")
    left.legend(loc="lower right")
    right.set_xlim(37.2, 39.6)
    right.set_ylim(-0.5, 12)
    right.set_xlabel(r"$V_\mathrm{bias}$ [V]")
    right.set_ylabel(r"d(ln $I$)/d$V_\mathrm{bias}$ [V$^\mathrm{-1}$]")
    right.legend(loc="upper right")
    label(left)
    label(right)
    save(fig, "fig1")


def fig_spectra():
    """Bar spectrum at two over-voltages, with the Gaussian fit of the 307 keV peak."""
    spectra = json.load(open(SPECTRA))
    width = spectra["adc_per_bin"]
    # mean and sigma printed by the lab software on the original plots
    fits = {"2.5": (290.84, 58.81), "2.9": (373.47, 73.76)}
    fig, axs = panels(sharey=True)
    for ax, (vov, (mu, sigma)) in zip(axs, fits.items()):
        counts = np.array([np.nan if c is None else c for c in spectra["spectra"][vov]])
        edges = width * np.arange(len(counts) + 1)
        centres = (edges[1:] + edges[:-1]) / 2
        near = np.abs(centres - mu) < 0.8 * sigma
        shape = gauss(centres[near], 1, mu, sigma)
        height = (counts[near] * shape).sum() / (shape**2).sum()
        ax.stairs(np.nan_to_num(counts, nan=2000), edges, fill=True, color="0.88")
        ax.stairs(np.nan_to_num(counts, nan=2000), edges, color="0.35", linewidth=0.6)
        x = np.linspace(mu - 0.9 * sigma, mu + 0.9 * sigma, 100)
        ax.plot(x, gauss(x, height, mu, sigma), color=COLOR_A, linewidth=1.8)
        ax.plot([mu, mu], [0, height], "--", color=COLOR_A, linewidth=0.9)
        ax.text(0.96, 0.93, rf"$V_\mathrm{{OV}}$ = {vov} V" + f"\npeak: {mu:.0f} ADC",
                transform=ax.transAxes, ha="right", va="top", linespacing=1.4)
        ax.set_xlim(0, 800)
        ax.set_ylim(0, 1300)
        ax.set_xlabel("energy [ADC]")
        label(ax, shift=0.16)  # clear of the low-energy peak
    axs[0].set_ylabel("counts")
    save(fig, "fig2")


def fig_fit(data, fits):
    """Fit of the peak position for one SiPM, and the shifts of all the bars of a module."""
    dm, chip = ana.EXAMPLE_DM, ana.EXAMPLE_CHIP
    bar, channel = ana.EXAMPLE_BAR, ana.EXAMPLE_CHANNEL
    fig, (left, right) = panels()

    fit, series = fits[dm][chip][bar][channel], data[dm][chip][bar][channel]
    ov, peak, err = np.array(ana.OV_VALUES), np.array(series["value"]), np.array(series["error"])
    shift = fit["VB_shift"]
    x = np.linspace(shift, 3.3, 200)
    left.plot(x, ana.func_fit(x, fit["N_coef"], shift), color="0.45", linewidth=1.2, zorder=1,
              label="fit")
    left.errorbar(ov, peak, err, label="data", **MARK_B)
    left.plot(shift, 0, "o", color=DARK, markersize=3.5)
    left.annotate(rf"$\mathrm{{\Delta}}V_\mathrm{{BR}}$ = {shift:.2f} V", (shift, 0), xytext=(-7, 24),
                  textcoords="offset points", color=DARK, fontsize=7.5, va="center",
                  arrowprops=dict(arrowstyle="-", color=DARK, linewidth=0.5, shrinkB=2.5))
    left.set_xlim(0.2, 3.3)
    left.set_ylim(-20, 330)
    left.set_xlabel(r"$V_\mathrm{OV}$ [V]")
    left.set_ylabel("peak position [ADC]")
    left.legend(loc="center right", bbox_to_anchor=(1.0, 0.3))
    print(f"fig3 {dm} {chip} {bar} {channel}: shift = {shift:.3f} +- {fit['VB_shift_error']:.3f} V, "
          f"chi2/ndf = {fit['chi2_ndof']:.2f}, peak {peak[0]:.0f}-{peak[-1]:.0f} ADC")

    for name, array, mark, line, dx in (("CH_1", "A", MARK_A, "-", -0.15), ("CH_2", "B", MARK_B, "--", 0.15)):
        value = np.array([fits[dm][chip][b][name]["VB_shift"] for b in ana.BAR_ORDER])
        error = np.array([fits[dm][chip][b][name]["VB_shift_error"] for b in ana.BAR_ORDER])
        good = np.isfinite(value) & (np.abs(value) <= 1) & (error > 0)
        mean = ana.weighted_average(value[good], error[good])
        right.axhline(mean, color=mark["color"], linestyle=line, linewidth=1.0, zorder=1)
        right.errorbar(np.arange(16)[good] + dx, value[good], error[good], label=f"array {array}", **mark)
        print(f"fig3 array {array}: weighted mean {mean:.3f} V, std {value[good].std():.3f} V, "
              f"{good.sum()}/16 bars")
    right.set_xlim(-0.8, 15.8)
    right.set_ylim(0.3, 1.1)
    right.xaxis.set_major_locator(MultipleLocator(3))
    right.xaxis.set_minor_locator(MultipleLocator(1))
    right.set_xlabel("bar number")
    right.set_ylabel(r"$\mathrm{\Delta}V_\mathrm{BR}$ [V]")
    right.legend(loc="upper right")
    label(left)
    label(right)
    save(fig, "fig3")


def module_values(fits):
    """V_BR of each sensor module from the two scans, as in ana.correlate_with_iv."""
    iv = json.load(open(ana.IV_FILE))
    nominal = {str(d["position"]): d["voltages"] for d in json.load(open(ana.STRUCT_FILE))["DMs"]}
    x, ex, y = [], [], []
    for dm in sorted(iv, key=int):
        if dm in ana.EXCLUDED_DMS:
            continue
        for chip in sorted(iv[dm], key=int):
            arrays = []
            for channel in ana.CHANNEL_TO_ARRAY:
                bars = [fits[f"DM_{dm}"][f"CHIP_{chip}"][b][channel] for b in ana.BAR_ORDER]
                value = np.array([b["VB_shift"] for b in bars])
                error = np.array([b["VB_shift_error"] for b in bars])
                good = np.isfinite(value) & (np.abs(value) <= 1) & (error > 0)
                arrays.append((ana.weighted_average(value[good], error[good]),
                               ana.weighted_average_error(error[good])))
            value, error = zip(*arrays)
            x.append(np.mean(list(nominal[dm][chip].values())) + ana.weighted_average(value, error))
            ex.append(ana.weighted_average_error(error))
            y.append(np.mean(list(iv[dm][chip].values())))
    return np.array(x), np.array(ex), np.array(y)


def fig_comparison(fits):
    """OV scan against IV scan for the 22 sensor modules, and their difference."""
    x, ex, y = module_values(fits)
    diff = x - y
    n, q, std = len(diff), -diff.mean(), diff.std(ddof=1)
    q_err = std / np.sqrt(n)
    print(f"fig4: n = {n}, q = {q:.3f} +- {q_err:.3f} V, <V_BR(IV)> = {y.mean():.2f} V, "
          f"bias = {100 * q / y.mean():.2f} +- {100 * q_err / y.mean():.2f} %, "
          f"spread = {100 * std / y.mean():.2f} +- {100 * std / y.mean() / np.sqrt(2 * (n - 1)):.2f} %, "
          f"r = {np.corrcoef(x, y)[0, 1]:.3f}")

    fig, (left, right) = panels(height=2.45)
    half = max(np.ptp(x), np.ptp(y)) / 2 * 1.3
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    line = np.array([cx - half, cx + half])
    left.plot(line, line + q, color=DARK, linewidth=1.0, zorder=1,
              label=f"$y = x + q$\n$q$ = ({q:.2f} $\\pm$ {q_err:.2f}) V".replace("-", "\N{MINUS SIGN}"))
    left.errorbar(x, y, xerr=ex, fmt="o", color=COLOR_B, markeredgecolor=DARK, markeredgewidth=0.5,
                  markersize=3.8, elinewidth=0.7, linestyle="none", zorder=2)
    left.set_xlim(cx - half, cx + half)
    left.set_ylim(cy - half, cy + half)
    left.set_aspect("equal")
    left.xaxis.set_major_locator(MultipleLocator(0.4))
    left.yaxis.set_major_locator(MultipleLocator(0.4))
    left.set_xlabel(r"$V_\mathrm{BR}^\mathrm{OV}$ [V]")
    left.set_ylabel(r"$V_\mathrm{BR}^\mathrm{IV}$ [V]")
    left.legend(loc="lower right")

    bins = int(np.ceil(np.sqrt(n))) * 3  # same binning as in the slides
    right.hist(diff, bins=bins, histtype="stepfilled", facecolor="#bfe7dc", edgecolor=COLOR_DIFF,
               linewidth=0.9)
    right.plot([diff.mean()] * 2, [0, 4.6], "--", color=DARK, linewidth=1.0)
    right.set_ylim(0, 6)
    right.yaxis.set_major_locator(MultipleLocator(1))
    right.yaxis.set_minor_locator(MultipleLocator(1))
    right.set_xlabel(r"$V_\mathrm{BR}^\mathrm{OV} - V_\mathrm{BR}^\mathrm{IV}$ [V]")
    right.set_ylabel("sensor modules")
    right.text(0.96, 0.95, f"mean = {diff.mean():.2f} V\nstd = {std:.2f} V", transform=right.transAxes,
               ha="right", va="top", fontsize=7.5, linespacing=1.4)
    label(left)
    label(right)
    save(fig, "fig4")


def main():
    use_cms_style()
    plt.rcParams.update(PAPER_STYLE)
    fig_iv()
    fig_spectra()
    data = ana.load_ov_scan()
    fits = ana.fit_vb_shifts(data)
    fig_fit(data, fits)
    fig_comparison(fits)


if __name__ == "__main__":
    main()
