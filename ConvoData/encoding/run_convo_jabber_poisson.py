"""
Poisson ridge duration controls for the conversation (speaking = self, listening = other) and Jabberwocky
data, with the same model, CV and nulls as run_podcast_poisson_matched.py (single 5-fold CV, per-neuron
lambda, 100 random-shuffle + 100 circular-shift nulls from the same fit).

Analyses (window tags from generate_listen_speak_windows.py / generate_jabberwocky_windows.py):
  durint    word-length windows: listening [on+80, off+80], speaking [on-100, off-100];
            predictors PCs + log(duration) + PC x log(duration)
  fixed250  listening [on+80, on+330], speaking [on-100, on+150]; PCs only
  fixed500  listening [on+80, on+580], speaking [on-100, on+400]; PCs only
Jabberwocky windows include the PTYFX clock fix (+574.9 s).

Usage:
    python3 -u encoding/run_convo_jabber_poisson.py --dataset convo --cond self --analysis durint --emb semantic:36
    python3 -u encoding/run_convo_jabber_poisson.py --dataset jabber --analysis fixed250 --emb syntax:0
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

import run_podcast_poisson_encoding as R
from run_podcast_poisson_matched import cv_stat
import spike_rates as SR

CONVO_SPIKES = "/scratch/aniluchavez/ConvoDATAS/SpikeWindows"
CONVO_SEMSYN = "/scratch/aniluchavez/ConvoDATAS/SemSynEmbeds"
JAB_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky"
OUT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoJabberPoissonResults"
TAGS = {"convo": {"durint": "durwin_m100tooffsetm100_p80tooffsetp80", "fixed250": "fixed250_m100_p80",
                  "fixed500": "fixed500_m100_p80"},
        "jabber": {"durint": "listen_p80tooffsetp80", "fixed250": "listen_p80toonsetp330",
                   "fixed500": "listen_p80toonsetp580"}}
MODE = {"durint": "int", "fixed250": "none", "fixed500": "none"}
CONVO_PATIENTS = ["PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###", "PTYFA_task###", "PTYFC_task###",
                  "PTYFF_task###", "PTYFG_task###", "PTYFI_task###", "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
                  "PTYFR_task###", "PTYFS_task###", "PTYFU_task###"]
JAB_PATIENTS = ["PTYFC_task###", "PTYFD_task###", "PTYFF_task###", "PTYFG_task###", "PTYFI_task###", "PTYFK_task###",
                "PTYFP_task###", "PTYFX_task###"]
LAMBDAS = np.logspace(7, -1, 17)
KFOLD, SEED, MIN_SHIFT, ALPHA, REGION = 5, 1, 100, 0.05, "hippocampus"


def load_meta_emb(semsyn_root, pid, emb):
    pdir = os.path.join(semsyn_root, pid, "npy_csv")
    meta = pd.read_csv(os.path.join(pdir, "word_meta.csv"))
    X = pd.read_csv(os.path.join(pdir, f"word_{emb[0]}{'' if emb[1] == 36 else '_layer0'}.csv")).values.astype(float)
    dup = meta["src_word_row"].duplicated(keep="first").values
    return meta.loc[~dup].reset_index(drop=True), X[~dup]


def convo_counts(pid, cond, tag):
    """Full-transcript count matrix [rows x neurons] (NaN outside cond) and window length (ms) per row."""
    d = os.path.join(CONVO_SPIKES, f"output_{'pt' + pid[2:]}_english_only_{tag}")
    assign, m_self, m_other, membership, n_rows = SR.load_speaker_assignment(d)
    win = pd.read_excel(SR._regress_dur_path(d))["regress_dur"].values.astype(float)
    mat = SR.load_condition_ordered(d, cond, REGION, assign, membership)
    if mat is None:
        return None, None
    rows = np.where(m_self if cond == "self" else m_other)[0]
    C = np.full((n_rows, mat.shape[1]), np.nan)
    C[rows] = mat
    return C, win


def jabber_counts(pid, tag):
    d = os.path.join(JAB_ROOT, "SpikeWindows", f"output_{pid}_{tag}")
    return np.load(os.path.join(d, f"{REGION}_spike_counts.npy")).astype(float), np.load(os.path.join(d, "regress_dur.npy"))


def run_patient(X, C, win_ms, mode, rng, n_null, chunk):
    good = np.isfinite(X).all(1) & np.isfinite(C).all(1) & (win_ms > 0)
    X, C, win = X[good], C[good], win_ms[good]
    n, U = C.shape
    if n < 50:                       # same minimum as run_all_ridge_encoding.py (Gaussian ridge)
        return None
    PC = R.pcs(X)
    P = torch.tensor(np.c_[np.ones(n), R.zs(PC)], dtype=R.DT, device=R.DEV)
    Y = torch.tensor(C.T, dtype=R.DT, device=R.DEV)
    D = torch.tensor(np.tile(R.zs(np.log(win)), (U, 1)), dtype=R.DT, device=R.DEV)   # word-length windows: win = duration
    O = torch.zeros_like(Y)
    folds = list(KFold(KFOLD, shuffle=True, random_state=SEED).split(np.arange(n)))
    obs = cv_stat(P, Y, O, D, mode, folds, chunk, LAMBDAS)
    base = cv_stat(P[:, :1], Y, O, D, "pred" if mode == "int" else "none", folds, chunk, np.array([0.0]))
    icpt = cv_stat(P[:, :1], Y, O, D, "none", folds, chunk, np.array([0.0]))
    r = {"n_words": n, "n_neurons": U, "min_shift": min(MIN_SHIFT, n // 5), "cvLL": obs.cpu().numpy(), "cvLL_baseline": base.cpu().numpy(),
         "cvLL_intercept": icpt.cpu().numpy(), "mcfadden_r2": (1 - obs / icpt).cpu().numpy()}
    per = max(1, chunk // U)
    for kind in ("shuffle", "shift"):
        idx = ([torch.as_tensor(rng.permutation(n), device=R.DEV) for _ in range(n_null)] if kind == "shuffle" else
               [torch.roll(torch.arange(n, device=R.DEV), int(k)) for k in rng.integers(min(MIN_SHIFT, n // 5), n - min(MIN_SHIFT, n // 5), n_null)])
        null = torch.empty(n_null, U, dtype=R.DT, device=R.DEV)
        for s in range(0, n_null, per):
            ii = idx[s:s + per]
            null[s:s + len(ii)] = cv_stat(P, torch.cat([Y[:, j] for j in ii]), torch.cat([O[:, j] for j in ii]),
                                          torch.cat([D[:, j] for j in ii]), mode, folds, chunk, LAMBDAS).view(len(ii), U)
        pv = ((1 + (null >= obs).sum(0)) / (1 + n_null)).cpu().numpy()
        r[f"nullLL_{kind}"], r[f"pval_{kind}"], r[f"is_sig_{kind}"] = null.cpu().numpy(), pv, pv < ALPHA
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["convo", "jabber"])
    ap.add_argument("--cond", default="listen", choices=["self", "other", "listen"])
    ap.add_argument("--analysis", required=True, choices=list(MODE))
    ap.add_argument("--emb", required=True)
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--n_null", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=1000)
    args = ap.parse_args()
    t, l = args.emb.split(":")
    emb = (t, int(l))
    tag = TAGS[args.dataset][args.analysis]
    patients = args.patients or (CONVO_PATIENTS if args.dataset == "convo" else JAB_PATIENTS)
    cond = args.cond if args.dataset == "convo" else "listen"
    os.makedirs(OUT_ROOT, exist_ok=True)
    out = os.path.join(OUT_ROOT, f"poisson_{args.dataset}_{cond}_{args.analysis}_{t}_layer{l}.pkl")
    res = {"dataset": args.dataset, "cond": cond, "analysis": args.analysis, "window_tag": tag,
           "embedding_type": t, "layer": int(l), "n_null": args.n_null, "patients": {}, "complete": False}
    if os.path.exists(out):
        res["patients"] = R.pickle.load(open(out, "rb"))["patients"]
    rng = np.random.default_rng(SEED)
    for pid in patients:
        if pid in res["patients"]:
            continue
        t0 = time.time()
        if args.dataset == "convo":
            meta, X = load_meta_emb(CONVO_SEMSYN, pid, emb)
            C_full, win_full = convo_counts(pid, cond, tag)
        else:
            meta, X = load_meta_emb(os.path.join(JAB_ROOT, "SemSynEmbeds"), pid, emb)
            C_full, win_full = jabber_counts(pid, tag)
        if C_full is None:
            print(f"  {pid}: no data", flush=True)
            continue
        src = meta["src_word_row"].values
        ok = (src >= 0) & (src < len(C_full))
        C = np.full((len(meta), C_full.shape[1]), np.nan)
        win = np.full(len(meta), np.nan)
        C[ok], win[ok] = C_full[src[ok]], win_full[src[ok]]
        r = run_patient(X, C, np.nan_to_num(win, nan=-1), MODE[args.analysis], rng, args.n_null, args.chunk)
        if r is None:
            print(f"  {pid}: too few words", flush=True)
            continue
        res["patients"][pid] = r
        R.save(res, out)
        print(f"  {pid}: {r['n_neurons']} units, {r['n_words']} words | sig shuffle {int(r['is_sig_shuffle'].sum())}, "
              f"shift {int(r['is_sig_shift'].sum())} | {time.time() - t0:.0f}s", flush=True)
    for kind in ("shuffle", "shift"):
        s = np.concatenate([v[f"is_sig_{kind}"] for v in res["patients"].values()])
        print(f"{args.dataset} {cond} {args.analysis} {t} L{l} [{kind}]: {s.sum()}/{len(s)} = {100 * s.mean():.1f}%", flush=True)
    res["complete"] = True
    R.save(res, out)


if __name__ == "__main__":
    main()
