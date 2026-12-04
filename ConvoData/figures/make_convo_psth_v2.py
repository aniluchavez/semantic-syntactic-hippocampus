"""
Conversation word-onset PSTHs for the hippocampal units of the 15 conversation patients, with the same
method as make_podcast_psth_v2.py: words preceded by >= GAP_MS of silence (previous word of any speaker),
onset response test per unit (signed-rank, rate in RESP vs [-300, 0] ms), BH FDR across units.
  listening (other speakers' words): RESP = [80, 400] ms
  speaking (patient's own words):    RESP = [-100, 300] ms (speech-planning activity starts before onset)
Uses only word onset/offset times and speaker labels, never word content (PHI).

Output: 6_figures/convo_psth_v2/onset_response_stats.csv and Figure 1D-format panels for the top units
(baseline rate >= 2 Hz, firing increase), listening in blue and speaking in red.

Usage: python3 -u figures/make_convo_psth_v2.py [--n_examples 3]
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, false_discovery_control
import matplotlib.pyplot as plt

import spike_rates as sr
import make_podcast_psth_v2 as P

OUT = os.path.join(P.B.ROOT, "6_figures", "convo_psth_v2")
RESP = {"listening": (80, 400), "speaking": (-100, 300)}
BASE = {"listening": (-300, 0), "speaking": (-600, -300)}
COLOR = {"listening": "#E4572E", "speaking": "#4A5A73"}
MAT_ROOT = "/scratch/aniluchavez/ConvoDATAS/SpikesMAT"
load_mat_data, get_cells_by_region = P.B._sp.load_mat_data, P.B._sp.get_cells_by_region
# copied from generate_listen_speak_windows.py (which runs its pipeline on import)
PATIENTS = [
    {"patient_ID": "PTYEU_task###", "patient": "ptYEU_task###", "mat_subdir": "YEU",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYEV_task###",  "patient": "ptYEV_task###",  "mat_subdir": "YEV",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYEY_task###",  "patient": "ptYEY_task###",  "mat_subdir": "YEY",
     "region_ranges": {"hippocampus": [(1,16)]}},
    {"patient_ID": "PTYEZ_task###",  "patient": "ptYEZ_task###",  "mat_subdir": "YEZ",
     "region_ranges": {"hippocampus": [(1,16)],         "ACC": [(17,24)]}},
    {"patient_ID": "PTYFA_task###",  "patient": "ptYFA_task###",  "mat_subdir": "YFA",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(17,24)]}},
    {"patient_ID": "PTYFC_task###",  "patient": "ptYFC_task###",  "mat_subdir": "YFC",
     "region_ranges": {"hippocampus": [(1,8),(33,48)],  "ACC": [(17,32),(49,64)]}},
    {"patient_ID": "PTYFF_task###",  "patient": "ptYFF_task###",  "mat_subdir": "YFF",
     "region_ranges": {"hippocampus": [(9,16),(25,40)], "ACC": [(17,24),(41,48)]}},
    {"patient_ID": "PTYFG_task###",  "patient": "ptYFG_task###",  "mat_subdir": "YFG",
     "region_ranges": {"hippocampus": [(9,16)],         "ACC": [(25,56)]}},
    {"patient_ID": "PTYFI_task###",  "patient": "ptYFI_task###",  "mat_subdir": "YFI",
     "region_ranges": {"hippocampus": [(1,8),(25,40)],  "ACC": [(9,16)]}},
    {"patient_ID": "PTYFK_task###",  "patient": "ptYFK_task###",  "mat_subdir": "YFK",
     "region_ranges": {"hippocampus": [(1,16),(25,40)], "ACC": [(49,56)]}},
    {"patient_ID": "PTYFM_task###", "patient": "ptYFM_task###", "mat_subdir": "YFM",
     "region_ranges": {"hippocampus": [(33,48)]}},
    {"patient_ID": "PTYFP_task###",  "patient": "ptYFP_task###",  "mat_subdir": "YFP",
     "region_ranges": {"hippocampus": [(17,24),(25,32),(49,56),(57,64)]}},
    {"patient_ID": "PTYFR_task###",  "patient": "ptYFR_task###",  "mat_subdir": "YFR",
     "region_ranges": {"hippocampus": [(1,16),(41,56)]}},
    {"patient_ID": "PTYFS_task###",  "patient": "ptYFS_task###",  "mat_subdir": "YFS",
     "region_ranges": {"hippocampus": [(1,24)]}},
    {"patient_ID": "PTYFU_task###", "patient": "ptYFU_task###", "mat_subdir": "YFU",
     "region_ranges": {"hippocampus": [(17,32),(41,56)]}},
]



def overlay(rels, name, label, xlim=(-50, 300), n_raster=150, seed=0, tight=False):
    """Figure 1E format: speaking and listening PSTHs overlaid, raster with listening rows on top of speaking rows."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.2, 3.3), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.08})
    w = (P.CENTERS >= xlim[0]) & (P.CENTERS <= xlim[1])
    lo, hi = np.inf, -np.inf
    for cond in ("speaking", "listening"):
        m, se = P.psth(rels[cond])
        a1.fill_between(P.CENTERS[w], (m - se)[w], (m + se)[w], color=COLOR[cond], alpha=0.25, linewidth=0)
        a1.plot(P.CENTERS[w], m[w], color=COLOR[cond], linewidth=2, label=cond)
        b = (m - se, m + se)
        lo, hi = min(lo, b[0][w].min()), max(hi, b[1][w].max())
    pad = (0.02, 0.04) if tight else (0.1, 0.15)
    a1.set_ylim(lo - pad[0] * (hi - lo), hi + pad[1] * (hi - lo))
    a1.yaxis.set_major_locator(plt.MaxNLocator(nbins=2, integer=True, min_n_ticks=3))
    a1.set_ylabel("firing rate", fontsize=10)
    a1.text(-0.02, 1.04, "Hz", transform=a1.transAxes, ha="right", va="bottom", fontsize=11)
    a1.text(0.98, 0.06, label, transform=a1.transAxes, ha="right", va="bottom", fontsize=11)
    a1.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.2)
    rng = np.random.default_rng(seed)
    n = min(n_raster, len(rels["speaking"]), len(rels["listening"]))
    row = 0
    for cond in ("speaking", "listening"):                      # speaking at the bottom, listening on top
        for k in np.sort(rng.choice(len(rels[cond]), n, replace=False)):
            r = rels[cond][k]
            r = r[(r >= xlim[0]) & (r <= xlim[1])]
            a2.plot(r, np.full(len(r), row), "|", color=COLOR[cond], markersize=1.6, markeredgewidth=0.5)
            row += 1
    a2.set_ylim(-0.5, row - 0.5)
    a2.set_yticks([])
    a2.set_ylabel("words", fontsize=10)
    a2.set_xlabel("time from word onset (ms)", fontsize=10)
    a2.set_xlim(*xlim)
    for a in (a1, a2):
        a.axvline(0, color="k", linestyle="--", linewidth=1.5, dashes=(3, 2))
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=10)
    P.save(fig, name, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap_ms", type=float, default=300)
    ap.add_argument("--n_examples", type=int, default=3)
    ap.add_argument("--min_rate", type=float, default=2.0)
    ap.add_argument("--n_overlay", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--unit", default=None, help="PATIENT_ID:unit, e.g. PTYFP_task###:75 (overlay for this unit only, zoomed)")
    ap.add_argument("--n_raster", type=int, default=150)
    ap.add_argument("--colors", nargs=2, default=None, metavar=("SPEAKING", "LISTENING"))
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    P.SIGMA = args.sigma
    if args.colors:
        COLOR["speaking"], COLOR["listening"] = args.colors
    os.makedirs(OUT, exist_ok=True)
    rows, keep = [], {}
    only = args.unit.split(":") if args.unit else None
    for cfg in PATIENTS:
        pid = cfg["patient_ID"]
        if only and pid != only[0]:
            continue
        d = sr.spike_dir_for(pid)
        mat = os.path.join(MAT_ROOT, cfg["mat_subdir"], f"{cfg['patient']}_new_spikes.mat")
        if d is None or not os.path.exists(mat):
            print(f"{pid}: skipped (missing windows dir or mat)")
            continue
        tx = pd.read_excel(sr._regress_dur_path(d), usecols=["onset", "offset"])
        on, off = tx["onset"].values.astype(float), tx["offset"].values.astype(float)
        _, m_self, m_other, _, _ = sr.load_speaker_assignment(d)
        o = np.argsort(on)
        prev_off = np.full(len(on), np.nan)
        prev_off[o[1:]] = np.maximum.accumulate(off[o])[:-1]            # latest offset of any earlier word
        spikes, qual, chan = load_mat_data(mat)
        units = get_cells_by_region(chan, qual, {"hippocampus": cfg["region_ranges"]["hippocampus"]})["hippocampus"]
        T = spikes.shape[0]
        ok = np.isfinite(on) & np.isfinite(off) & np.isfinite(prev_off) & (on - prev_off >= args.gap_ms) \
            & (on - P.PRE >= 0) & (on + P.POST <= T)
        masks = {"listening": ok & m_other, "speaking": ok & m_self}
        for u in units:
            if only and int(u) != int(only[1]):
                continue
            col = spikes[:, u]
            st = np.sort(np.flatnonzero(col.toarray().ravel() if hasattr(col, "toarray") else np.asarray(col).ravel())).astype(float)
            for cond, m in masks.items():
                if m.sum() < 20:
                    continue
                rel = P.aligned(st, on[m])
                r, b = P.rate_in(rel, *RESP[cond]), P.rate_in(rel, *BASE[cond])
                p = wilcoxon(r, b).pvalue if np.any(r != b) else 1.0
                rows.append({"patient": pid, "unit": int(u), "condition": cond, "n_words": int(m.sum()),
                             "rate_resp": r.mean(), "rate_base": b.mean(), "p": p})
                keep[(pid, int(u), cond)] = (rel, (off - on)[m])
        print(f"{pid}: {len(units)} hippocampal units, {int(masks['listening'].sum())} listening / "
              f"{int(masks['speaking'].sum())} speaking post-pause words", flush=True)
    if only:
        u = int(only[1])
        rels = {c: keep[(only[0], u, c)][0] for c in ("speaking", "listening")}
        overlay(rels, f"overlay_{only[0]}_u{u}_zoom{args.suffix}", f"{only[0][2:5]}, unit {u}", n_raster=args.n_raster, tight=True)
        return
    # speaking vs listening examples (Figure 1E format): rate in [-50, 300] ms, rank-sum, FDR
    cmp = []
    for (pid, u, cond) in keep:
        if cond != "speaking" or (pid, u, "listening") not in keep:
            continue
        rs, rl = (P.rate_in(keep[(pid, u, c)][0], -50, 300) for c in ("speaking", "listening"))
        cmp.append({"patient": pid, "unit": u, "rate_speaking": rs.mean(), "rate_listening": rl.mean(),
                    "n_speaking": len(rs), "n_listening": len(rl), "p": mannwhitneyu(rs, rl).pvalue})
    cmp = pd.DataFrame(cmp)
    cmp["q"] = false_discovery_control(cmp.p.values, method="bh")
    cmp.to_csv(os.path.join(OUT, "speaking_vs_listening_stats.csv"), index=False)
    sig = cmp.q < 0.05
    print(f"speaking vs listening [-50, 300] ms: {sig.sum()}/{len(cmp)} units differ (q < 0.05), "
          f"{(sig & (cmp.rate_speaking > cmp.rate_listening)).sum()} higher for speaking")
    good = cmp[sig & (cmp[["rate_speaking", "rate_listening"]].min(1) >= args.min_rate)
               & (cmp[["n_speaking", "n_listening"]].min(1) >= 50)].sort_values("p").head(args.n_overlay)
    for _, r in good.iterrows():
        name = f"overlay_{r.patient}_u{r.unit}"
        overlay({c: keep[(r.patient, r.unit, c)][0] for c in ("speaking", "listening")}, name,
                f"{r.patient[2:5]}, unit {r.unit}")
        print(f"  {name}: speaking {r.rate_speaking:.1f} vs listening {r.rate_listening:.1f} Hz "
              f"(n = {r.n_speaking}/{r.n_listening}), q = {r.q:.2g}")

    df = pd.DataFrame(rows)
    df["q"] = np.nan
    for cond in RESP:
        c = df.condition == cond
        df.loc[c, "q"] = false_discovery_control(df.loc[c, "p"].values, method="bh")
    df["direction"] = np.where(df.rate_resp > df.rate_base, "increase", "decrease")
    df.to_csv(os.path.join(OUT, "onset_response_stats.csv"), index=False)
    for cond in RESP:
        c = df[df.condition == cond]
        sig = c.q < 0.05
        print(f"{cond}: {len(c)} units | responsive (q < 0.05) {sig.sum()} ({100 * sig.mean():.1f}%), "
              f"{(sig & (c.direction == 'increase')).sum()} increase, {(sig & (c.direction == 'decrease')).sum()} decrease")
        top = c[sig & (c.direction == "increase") & (c.rate_base >= args.min_rate)].sort_values("p").head(args.n_examples)
        for _, r in top.iterrows():
            rel, dur = keep[(r.patient, r.unit, cond)]
            name = f"panel_{cond}_{r.patient}_u{r.unit}"
            P.panel({"rel": rel, "dur": dur}, name, f"{r.patient[2:5]}, unit {r.unit}", (-100, 300), color=COLOR[cond], out=OUT)
            print(f"  {name}: base {r.rate_base:.1f} Hz -> {r.rate_resp:.1f} Hz, n = {r.n_words}, q = {r.q:.2g}")


if __name__ == "__main__":
    main()
