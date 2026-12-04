"""
Conversation-data equivalent of make_beta_magnitude_bars.py: bar plot of
standardized beta magnitudes (mean |beta| per neuron, averaged over the PCs
within each predictor block: semantic, syntax, interaction), pooled across
all 15 conversation-data patients (625 neurons per condition), one figure
per condition x layer (4 total: main model + full model side by side).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_beta_magnitude_bars_convo.py
"""
import os
import pickle
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# editable text in Illustrator: TrueType/CID embedding (not Type 3 outlines), Helvetica-metric font,
# and math text in the same font so it stays editable too
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
})

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
IN_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults"
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
NPC_INT = 3
CONDITIONS = {"self": "speaking", "other": "listening"}

WORD_C = "#2A9D8F"
CONTEXT_C = "#7B5FC4"
INTERACT_C = "#E8A317"


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def per_neuron_mean_abs_beta(Beta, lo, hi):
    return np.abs(Beta[lo:hi]).mean(axis=0)


def draw_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0)
    ax.text((x1 + x2) / 2, y + h * 1.15, text, ha="center", va="bottom", fontsize=9)


def load_pooled_betas(cond, layer):
    sem_main, syn_main = [], []
    sem_full, syn_full, int_full = [], [], []
    for pid in ALL_PATIENTS:
        pkl_path = os.path.join(IN_ROOT, pid, f"hippocampus_{cond}_three_models_ols_layer{layer}_nPC{NPC_INT}.pkl")
        if not os.path.exists(pkl_path):
            continue
        with open(pkl_path, "rb") as f:
            r = pickle.load(f)
        Beta_main = r["main"]["Beta"]
        sem_main.append(per_neuron_mean_abs_beta(Beta_main, 1, 1 + NPC_INT))
        syn_main.append(per_neuron_mean_abs_beta(Beta_main, 1 + NPC_INT, 1 + 2 * NPC_INT))
        Beta_full = r["full"]["Beta"]
        g = r["full_predictor_groups"]
        sem_full.append(per_neuron_mean_abs_beta(Beta_full, *g["word"]))
        syn_full.append(per_neuron_mean_abs_beta(Beta_full, *g["context"]))
        int_full.append(per_neuron_mean_abs_beta(Beta_full, *g["interaction"]))
    return (np.concatenate(sem_main), np.concatenate(syn_main),
            np.concatenate(sem_full), np.concatenate(syn_full), np.concatenate(int_full))


def draw_m2(ax, ymax_shared, sem_vals, syn_vals, cond_label, layer):
    means = [sem_vals.mean(), syn_vals.mean()]
    sems = [sem_vals.std(ddof=1) / np.sqrt(len(sem_vals)), syn_vals.std(ddof=1) / np.sqrt(len(syn_vals))]
    colors = [WORD_C, CONTEXT_C]
    x = [0, 1]
    ax.bar(x, means, yerr=sems, color=colors, capsize=4, width=0.6, error_kw=dict(linewidth=1.3))
    ax.set_xticks(x)
    ax.set_xticklabels([r"$|\beta_{semantic}|$", r"$|\beta_{syntax}|$"])
    ax.set_ylabel("mean |standardized beta|")
    ax.set_title(f"main model: semantic + syntax\n({cond_label}, layer {layer})", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _, p = wilcoxon(sem_vals, syn_vals)
    ymax = max(m + s for m, s in zip(means, sems))   # brackets sit just above this panel's bars
    draw_bracket(ax, 0, 1, ymax * 1.08, ymax * 0.04, sig_stars(p))
    ax.set_ylim(0, ymax_shared * 1.55)   # same y scale in every panel/figure of this set


def draw_m3(ax, ymax_shared, sem_vals, syn_vals, int_vals, cond_label, layer):
    means = [sem_vals.mean(), syn_vals.mean(), int_vals.mean()]
    sems = [v.std(ddof=1) / np.sqrt(len(v)) for v in (sem_vals, syn_vals, int_vals)]
    colors = [WORD_C, CONTEXT_C, INTERACT_C]
    x = [0, 1, 2]
    ax.bar(x, means, yerr=sems, color=colors, capsize=4, width=0.6, error_kw=dict(linewidth=1.3))
    ax.set_xticks(x)
    ax.set_xticklabels([r"$|\beta_{semantic}|$", r"$|\beta_{syntax}|$", r"$|\beta_{interaction}|$"])
    ax.set_ylabel("mean |standardized beta|")
    ax.set_title(f"full model: semantic + syntax + interaction\n({cond_label}, layer {layer})",
                 fontsize=11, color="#B8860B")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pairs = [(0, 1, sem_vals, syn_vals), (1, 2, syn_vals, int_vals), (0, 2, sem_vals, int_vals)]
    ymax = max(m + s for m, s in zip(means, sems))   # brackets sit just above this panel's bars
    for i, (xi, xj, a, b) in enumerate(pairs):
        _, p = wilcoxon(a, b)
        y = ymax * (1.08 + i * 0.14)
        draw_bracket(ax, xi, xj, y, ymax * 0.04, sig_stars(p))
    ax.set_ylim(0, ymax_shared * 1.55)   # same y scale in every panel/figure of this set


def main():
    data = {(c, l): load_pooled_betas(c, l) for c in CONDITIONS for l in (0, 36)}
    ymax_shared = max(v.mean() + v.std(ddof=1) / np.sqrt(len(v))
                      for blocks in data.values() for v in blocks)   # common y-axis for all 4 figures
    for cond, cond_label in CONDITIONS.items():
        for layer in (0, 36):
            sem_main, syn_main, sem_full, syn_full, int_full = data[(cond, layer)]

            fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
            draw_m2(axes[0], ymax_shared, sem_main, syn_main, cond_label, layer)
            draw_m3(axes[1], ymax_shared, sem_full, syn_full, int_full, cond_label, layer)
            fig.tight_layout()

            for ext in ("png", "pdf", "svg"):
                kw = {"dpi": 200} if ext == "png" else {}
                fig.savefig(os.path.join(FIG_DIR, f"beta_magnitude_convo_{cond}_layer{layer}.{ext}"), **kw)
            plt.close(fig)
            print(f"Saved beta_magnitude_convo_{cond}_layer{layer}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
