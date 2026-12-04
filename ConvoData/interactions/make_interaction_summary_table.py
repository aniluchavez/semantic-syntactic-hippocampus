"""
Summary table figure for the podcast semantic x syntax three-model interaction
encoding test (run_podcast_encoding_interaction.py /
ridge_encoding_core.run_ridge_encoding_three_models): main-effects-only vs
interaction-only vs full model, at nPC_int=8 (overfits) and nPC_int=3 (better
behaved), both layers. Combines: nSig, mean deltaLL among significant
neurons, Cox-Snell pseudo-R2 effect size, and best-fit-model win counts (out
of n_neurons) - answers "which model fits best" and "how big is the
interaction effect size". A second small table gives the refit beta
coefficient magnitudes (nPC=3, full model, from the OLS run) - answers "are
the interaction coefficients meaningful relative to main effects".

Computed live from the pkls under PodcastEncodingInteractionResults/ (ridge:
three_models_layer{0,36}_nPC{3,8}.pkl, OLS: three_models_ols_layer{0,36}_nPC3.pkl)
rather than hardcoded - safe to rerun after any hpc_rates498.mat update.

Cox-Snell pseudo-R^2 = 1 - exp(-2*deltaLL_obs / n_words), applied per-neuron
then averaged over significant neurons (validated to reproduce this table's
previous hardcoded values exactly from the saved deltaLL_obs/n_words).

Best-fit wins: per neuron, which of {main, interact, full} has the highest
obsStat (CV log-likelihood at that neuron's best lambda) - argmax across the
three ridge pkls for that (nPC, layer).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/make_interaction_summary_table.py
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/PodcastEncodingInteractionResults"
FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

BLUE = "#3355CC"
MAIN_BG = "#E3E9FB"
INTERACT_BG = "#FBE9D6"
FULL_BG = "#E4F5E9"
HEADER_BG = "#2B2D42"
MODEL_COLOR = {"main": "#2A4BB8", "interact": "#C97A1E", "full": "#1E8A4C"}
MODEL_BG = {"main": MAIN_BG, "interact": INTERACT_BG, "full": FULL_BG}
MODEL_NAMES = ["main", "interact", "full"]
NPCS = [8, 3]
LAYERS = [0, 36]


def load_ridge(nPC, layer):
    path = os.path.join(RESULTS_DIR, f"three_models_layer{layer}_nPC{nPC}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def build_rows():
    rows = []
    n_neurons = None
    for nPC in NPCS:
        for layer in LAYERS:
            d = load_ridge(nPC, layer)
            n_neurons = d["n_neurons"]
            n_words = d["n_words"]
            obsStat = {m: d[m]["obsStat"] for m in MODEL_NAMES}
            best_model_idx = np.argmax(np.stack([obsStat[m] for m in MODEL_NAMES], axis=0), axis=0)
            wins = {m: int((best_model_idx == i).sum()) for i, m in enumerate(MODEL_NAMES)}
            for m in MODEL_NAMES:
                is_sig = d[m]["is_sig"]
                nSig = d[m]["nSig"]
                pct = 100 * nSig / n_neurons
                dll_sig = d[m]["deltaLL_obs"][is_sig]
                mean_dll = float(dll_sig.mean()) if nSig > 0 else float("nan")
                pseudo_r2 = 1 - np.exp(-2 * dll_sig / n_words)
                mean_r2 = float(pseudo_r2.mean()) if nSig > 0 else float("nan")
                rows.append((nPC, layer, m, nSig, pct, mean_dll, mean_r2, wins[m]))
    return rows, n_neurons


def build_beta_rows():
    beta_rows = []
    for layer in LAYERS:
        path = os.path.join(RESULTS_DIR, f"three_models_ols_layer{layer}_nPC3.pkl")
        with open(path, "rb") as f:
            d = pickle.load(f)
        full = d["full"]
        is_sig = full["is_sig"]
        n = int(is_sig.sum())
        groups = d["full_predictor_groups"]
        Beta = full["Beta"]  # [1+p x n_neurons], row 0 = intercept
        if n == 0:
            beta_rows.append((layer, 0, float("nan"), float("nan"), float("nan")))
            continue
        wlo, whi = groups["word"]
        clo, chi = groups["context"]
        ilo, ihi = groups["interaction"]
        mean_word = float(np.abs(Beta[wlo:whi][:, is_sig]).mean())
        mean_ctx = float(np.abs(Beta[clo:chi][:, is_sig]).mean())
        mean_int = float(np.abs(Beta[ilo:ihi][:, is_sig]).mean())
        beta_rows.append((layer, n, mean_word, mean_ctx, mean_int))
    return beta_rows


def main():
    rows, n_neurons = build_rows()
    beta_rows = build_beta_rows()

    col_labels = ["nPC", "Layer", "Model", f"nSig / {n_neurons}", "% sig", "mean ΔLL\n(sig neurons)",
                  "pseudo-R²\n(sig neurons)", f"best-fit\nwins (/{n_neurons})"]
    beta_cols = ["Layer", "n sig (full)", "mean |β| semantic PC", "mean |β| syntax PC", "mean |β| interaction"]

    n_rows = len(rows)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 0.5 * n_rows + 0.4 * len(beta_rows) + 3.2),
                                    gridspec_kw={"height_ratios": [n_rows, len(beta_rows) + 1.6]})
    ax1.axis("off")
    ax2.axis("off")

    cell_text = []
    for nPC, layer, model, nSig, pct, dll, r2, wins in rows:
        cell_text.append([
            str(nPC), f"L{layer}", model, f"{nSig}/{n_neurons}", f"{pct:.1f}%",
            f"{dll:+.2f}", f"{r2:+.5f}", f"{wins}",
        ])

    tbl = ax1.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.75)

    n_cols = len(col_labels)
    for c in range(n_cols):
        cell = tbl[0, c]
        cell.set_facecolor(HEADER_BG)
        cell.set_text_props(color="white", weight="bold")

    for r, row in enumerate(rows, start=1):
        nPC, layer, model = row[0], row[1], row[2]
        bg = MODEL_BG[model]
        fg = MODEL_COLOR[model]
        for c in range(n_cols):
            cell = tbl[r, c]
            cell.set_facecolor(bg)
            if c == 2:
                cell.set_text_props(color=fg, weight="bold")
        if r > 1 and rows[r - 2][0] == nPC and rows[r - 2][1] == layer:
            tbl[r, 0].get_text().set_text("")
            tbl[r, 1].get_text().set_text("")

    ax1.set_title("Podcast semantic × syntax interaction encoding — model comparison\n"
                   "(main = semantic+syntax PCs; interact = interaction terms only; full = both)",
                   fontsize=13, pad=8)

    beta_cell_text = [[f"L{layer}", str(n), f"{a:.3f}", f"{b:.3f}", f"{c:.3f}"]
                       for layer, n, a, b, c in beta_rows]
    tbl2 = ax2.table(cellText=beta_cell_text, colLabels=beta_cols, loc="center", cellLoc="center")
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(10)
    tbl2.scale(1, 1.75)
    for c in range(len(beta_cols)):
        cell = tbl2[0, c]
        cell.set_facecolor(HEADER_BG)
        cell.set_text_props(color="white", weight="bold")
    for r in range(1, len(beta_rows) + 1):
        for c in range(len(beta_cols)):
            tbl2[r, c].set_facecolor("#F2F2F2")
        tbl2[r, 4].set_text_props(color=MODEL_COLOR["interact"], weight="bold")
    ax2.set_title("Refit OLS coefficients, full model, nPC=3 (neurons significant in 'full')",
                   fontsize=12, pad=8)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"podcast_interaction_summary_table.{ext}"), **kw)
    plt.close(fig)
    print(f"Saved podcast_interaction_summary_table.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
