"""
Podcast word-onset PSTHs for the 528 hippocampal units (same files, channels and word clocks as
build_podcast_counts.py), designed to show the onset response clearly:
  - aligned to words preceded by >= GAP_MS of silence (previous word's offset), so the pre-onset baseline
    is not the response to the previous word; all words are also computed for comparison
  - window -500..+1000 ms, 10-ms bins, Gaussian smoothing (sigma 20 ms)
  - per unit: response test, two-sided Wilcoxon signed-rank of rate in [80, 400] ms vs [-300, 0] ms
    across post-pause words, BH FDR across units
Figures (6_figures/podcast_psth_v2/):
  population.{png,pdf,svg}  heatmap of baseline z-scored PSTHs (all units, sorted by peak latency) and
                            the mean +- s.e.m. across responsive units
  example_{PT}_u{i}.{...}   raster sorted by word duration (offset ticks) + PSTH, for top responsive units
Table: 6_figures/podcast_psth_v2/onset_response_stats.csv

Usage: python3 -u figures/make_podcast_psth_v2.py [--gap_ms 300] [--n_examples 6]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon, false_discovery_control

import build_podcast_counts as B

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

OUT = os.path.join(B.ROOT, "6_figures", "podcast_psth_v2")
PRE, POST, BIN, SIGMA = 500, 1000, 10, 20
EDGES = np.arange(-PRE, POST + BIN, BIN)
CENTERS = EDGES[:-1] + BIN / 2
RESP, BASE = (80, 400), (-300, 0)
COLOR = "#F28E2B"


def aligned(st, on):
    """Spike times (ms) relative to each onset within [-PRE, POST): list of arrays."""
    lo, hi = np.searchsorted(st, on - PRE), np.searchsorted(st, on + POST)
    return [st[a:b] - o for a, b, o in zip(lo, hi, on)]


def rate_in(rel, a, b):
    return np.array([np.sum((r >= a) & (r < b)) for r in rel]) / ((b - a) / 1000)


def psth(rel):
    h = np.array([np.histogram(r, EDGES)[0] for r in rel], float) * (1000 / BIN)
    return gaussian_filter1d(h.mean(0), SIGMA / BIN), gaussian_filter1d(h.std(0, ddof=1) / np.sqrt(len(h)), SIGMA / BIN)


def save(fig, name, out=None):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out or OUT, f"{name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def example(u, name, xlim=(-PRE, POST), y_from_zero=True):
    rel, dur = u["rel"], u["dur"]
    order = np.argsort(dur)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.2, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for row, k in enumerate(order):
        a1.plot(rel[k], np.full(len(rel[k]), row), "|", color="0.15", markersize=1.2, markeredgewidth=0.4)
    a1.plot(dur[order], np.arange(len(order)), color=COLOR, linewidth=1, label="word offset")
    a1.set_ylim(-0.5, len(order) - 0.5)
    a1.set_ylabel("words (sorted by duration)")
    a1.set_yticks([])
    m, s = psth(rel)
    a2.fill_between(CENTERS, m - s, m + s, color=COLOR, alpha=0.25, linewidth=0)
    a2.plot(CENTERS, m, color=COLOR, linewidth=1.6)
    if y_from_zero:
        a2.set_ylim(0, None)
    else:
        w = (CENTERS >= xlim[0]) & (CENTERS <= xlim[1])
        lo, hi = (m - s)[w].min(), (m + s)[w].max()
        a2.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    a2.set_ylabel("firing rate (Hz)")
    a2.set_xlabel("time from word onset (ms)")
    for a in (a1, a2):
        a.axvline(0, color="0.4", linestyle="--", linewidth=0.8)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    a2.set_xlim(*xlim)
    a1.set_title(f"pt. {u['patient']} unit {u['unit']}  (n = {len(rel)} words, q = {u['q']:.1g})", fontsize=8)
    fig.tight_layout()
    save(fig, name)


def panel(u, name, label, xlim, color=COLOR, out=None):
    """Figure 1D format: PSTH on top (Hz over the axis, label bottom right), orange raster below (sorted by duration)."""
    m, se = psth(u["rel"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.2, 3.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.08})
    w = (CENTERS >= xlim[0]) & (CENTERS <= xlim[1])
    a1.fill_between(CENTERS[w], (m - se)[w], (m + se)[w], color=color, alpha=0.3, linewidth=0)
    a1.plot(CENTERS[w], m[w], color=color, linewidth=2)
    lo, hi = (m - se)[w].min(), (m + se)[w].max()
    a1.set_ylim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
    a1.yaxis.set_major_locator(plt.MaxNLocator(nbins=2, integer=True, min_n_ticks=3))
    a1.set_ylabel("firing rate", fontsize=10)
    a1.text(-0.02, 1.04, "Hz", transform=a1.transAxes, ha="right", va="bottom", fontsize=11)
    a1.text(0.98, 0.06, label, transform=a1.transAxes, ha="right", va="bottom", fontsize=11)
    order = np.argsort(u["dur"])                     # same raster as example(): all words, sorted by duration
    for row, k in enumerate(order):
        a2.plot(u["rel"][k], np.full(len(u["rel"][k]), row), "|", color=color, markersize=1.2, markeredgewidth=0.4)
    a2.set_ylim(-0.5, len(order) - 0.5)
    a2.set_yticks([])
    a2.set_ylabel("words", fontsize=10)
    a2.set_xlabel("time from word onset (ms)", fontsize=10)
    a2.set_xlim(*xlim)
    for a in (a1, a2):
        a.axvline(0, color="k", linestyle="--", linewidth=1.5, dashes=(3, 2))
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=10)
    save(fig, name, out)


def main():
    global SIGMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap_ms", type=float, default=300)
    ap.add_argument("--n_examples", type=int, default=6)
    ap.add_argument("--min_rate", type=float, default=2.0, help="example units: baseline rate >= this (Hz)")
    ap.add_argument("--unit", default=None, help="PT:unit (e.g. YFC:30): only redraw this example, zoomed")
    ap.add_argument("--xlim", type=float, nargs=2, default=[-300, 300])
    ap.add_argument("--panel_label", default=None, help='Figure 1D-format panel with this label, e.g. "Pt8, unit 30"')
    ap.add_argument("--sigma", type=float, default=20.0, help="Gaussian smoothing sigma (ms)")
    args = ap.parse_args()
    SIGMA = args.sigma
    if args.unit:
        pt, ui = args.unit.split(":")
        p, ui = pt.lower(), int(ui)
        path = os.path.join(B.ROOT, "ptYFX_task###_spikes.mat") if p == "yfx" else os.path.join(B.DATA, B.FILES[p])
        S, chan, qual = B.load_spikes(path)
        on, off = B.word_times(p)
        prev_off = np.r_[np.nan, off[:-1]]
        ok = np.isfinite(on) & np.isfinite(off) & (on - PRE >= 0) & (on + POST <= S.shape[0])
        pause = ok & np.isfinite(prev_off) & (on - prev_off >= args.gap_ms)
        st = np.sort(S[:, ui].nonzero()[0]).astype(float)
        rel = aligned(st, on[pause])
        q = pd.read_csv(os.path.join(OUT, "onset_response_stats.csv")).query("patient == @pt.upper() and unit == @ui").q.iloc[0]
        if args.panel_label:
            panel({"rel": rel, "dur": (off - on)[pause]}, f"panel_{pt.upper()}_u{ui}_sigma{args.sigma:g}_x{args.xlim[0]:g}to{args.xlim[1]:g}",
                  args.panel_label, tuple(args.xlim))
            print(f"saved panel {pt.upper()} unit {ui}")
            return
        example({"patient": pt.upper(), "unit": ui, "rel": rel, "dur": (off - on)[pause], "q": q},
                f"example_{pt.upper()}_u{ui}_zoom" + ("" if args.sigma == 20 else f"_sigma{args.sigma:g}")
                + ("" if args.xlim == [-300, 300] else f"_x{args.xlim[0]:g}to{args.xlim[1]:g}"), xlim=tuple(args.xlim), y_from_zero=False)
        print(f"saved {OUT}/example_{pt.upper()}_u{ui}_zoom")
        return
    os.makedirs(OUT, exist_ok=True)
    units = []
    for p in B.PATIENTS:
        path = os.path.join(B.ROOT, "ptYFX_task###_spikes.mat") if p == "yfx" else os.path.join(B.DATA, B.FILES[p])
        S, chan, qual = B.load_spikes(path)
        on, off = B.word_times(p)
        prev_off = np.r_[np.nan, off[:-1]]
        ok = np.isfinite(on) & np.isfinite(off) & (on - PRE >= 0) & (on + POST <= S.shape[0])
        pause = ok & np.isfinite(prev_off) & (on - prev_off >= args.gap_ms)
        for u in B.hippocampal(p, chan):
            st = np.sort(S[:, u].nonzero()[0]).astype(float)
            rel = aligned(st, on[pause])
            r, b = rate_in(rel, *RESP), rate_in(rel, *BASE)
            pval = wilcoxon(r, b).pvalue if np.any(r != b) else 1.0
            m_all, _ = psth(aligned(st, on[ok]))
            units.append({"patient": p.upper(), "unit": int(u), "quality": qual[u], "n_pause": int(pause.sum()),
                          "rate_resp": r.mean(), "rate_base": b.mean(), "p": pval, "rel": rel,
                          "dur": (off - on)[pause], "psth_all": m_all})
        print(f"{p}: {len(B.hippocampal(p, chan))} units, {int(pause.sum())} post-pause words / {int(ok.sum())}", flush=True)
    q = false_discovery_control(np.array([u["p"] for u in units]), method="bh")
    for u, qi in zip(units, q):
        u["q"] = qi
    df = pd.DataFrame([{k: v for k, v in u.items() if k not in ("rel", "dur", "psth_all")} for u in units])
    df["direction"] = np.where(df.rate_resp > df.rate_base, "increase", "decrease")
    df.to_csv(os.path.join(OUT, "onset_response_stats.csv"), index=False)
    sig = df.q < 0.05
    print(f"{len(df)} units | onset-responsive (FDR q < 0.05): {sig.sum()} ({100 * sig.mean():.1f}%), "
          f"{(sig & (df.direction == 'increase')).sum()} increase, {(sig & (df.direction == 'decrease')).sum()} decrease")

    # population: baseline z-scored PSTHs
    # sorted on odd words, plotted on even words (cross-validated, so the order is not fit to noise)
    bm = (CENTERS >= BASE[0]) & (CENTERS < BASE[1])
    rm = (CENTERS >= 0) & (CENTERS < 600)

    def zs(rel):
        M = np.array([psth(r)[0] for r in rel])
        return np.clip((M - M[:, bm].mean(1, keepdims=True)) / (M[:, bm].std(1, keepdims=True) + 1e-9), -5, 5)
    Zodd = zs([u["rel"][1::2] for u in units])
    Z = zs([u["rel"][0::2] for u in units])
    order = np.argsort(np.argmax(np.abs(Zodd[:, rm]), 1))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    im = a1.imshow(Z[order], aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4, extent=[-PRE, POST, len(Z), 0],
                   interpolation="nearest")
    a1.set_ylabel("units (sorted by peak latency, held-out words)")
    fig.colorbar(im, ax=a1, label="z (vs. baseline)", shrink=0.8)
    for lab, mask, col in (("increase", sig.values & (df.direction == "increase").values, COLOR),
                           ("decrease", sig.values & (df.direction == "decrease").values, "#4C72B0")):
        if mask.sum():
            m, s = Z[mask].mean(0), Z[mask].std(0, ddof=1) / np.sqrt(mask.sum())
            a2.fill_between(CENTERS, m - s, m + s, color=col, alpha=0.25, linewidth=0)
            a2.plot(CENTERS, m, color=col, linewidth=1.6, label=f"{lab} (n = {mask.sum()})")
    a2.set_ylabel("z (vs. baseline)")
    a2.set_xlabel("time from word onset (ms)")
    a2.legend(frameon=False, fontsize=7)
    for a in (a1, a2):
        a.axvline(0, color="0.3", linestyle="--", linewidth=0.8)
        a.tick_params(labelsize=8)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "population")

    good = sig & (df.direction == "increase") & (df.rate_base >= args.min_rate)
    for i in df[good].sort_values("p").index[:args.n_examples]:
        example(units[i], f"example_{units[i]['patient']}_u{units[i]['unit']}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
