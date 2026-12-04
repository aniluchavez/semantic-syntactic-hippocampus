"""
Encoding-based PAIRS analysis for the conversation-data patients, split by
condition (self=speaking, other=listening), for apples-to-apples comparison
with the podcast PAIRS analysis (pairs_analysis.py).

Unlike Jabberwocky (identical stimulus across patients -> literal neuron
pooling into one shared design matrix), each conversation-data patient has
a unique conversation (unique vocabulary), so there is no shared word axis
to pool on. Instead, each patient's own "full" OLS model
(ridge_encoding_core.run_ols_three_models, already fit per patient x
condition x layer by run_convo_encoding_interaction_ols.py) is used to get
that patient's own per-neuron (||beta_semantic||, ||beta_syntax||) tuning
vector - same construction as the podcast/Jabberwocky PAIRS feature - and
these per-neuron vectors are then pooled ACROSS patients (not across
different patients' words) into one population per condition x layer
(625 neurons each, matching the pooled neuron count in
convo_encoding_combined.pdf).

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u pairs/pairs_convo_analysis.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import pickle
import numpy as np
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

from pairs_analysis import pairs_test, FIG_DIR

ALL_PATIENTS = [
    "PTYEU_task###", "PTYEV_task###", "PTYEY_task###", "PTYEZ_task###",
    "PTYFA_task###",  "PTYFC_task###", "PTYFF_task###", "PTYFG_task###",
    "PTYFI_task###",  "PTYFK_task###", "PTYFM_task###", "PTYFP_task###",
    "PTYFR_task###",  "PTYFS_task###", "PTYFU_task###",
]
IN_ROOT = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults"
OUT_ROOT = "/scratch/aniluchavez/ConvoDATAS/PairsResults"
NPC_INT = 3
CONDITIONS = {"self": "speaking", "other": "listening"}


def pooled_features(cond, layer):
    sem_loadings, syn_loadings = [], []
    n_patients_used = 0
    for pid in ALL_PATIENTS:
        pkl_path = os.path.join(IN_ROOT, pid, f"hippocampus_{cond}_three_models_ols_layer{layer}_nPC{NPC_INT}.pkl")
        if not os.path.exists(pkl_path):
            print(f"  [skip] {pid} {cond} L{layer}: no results file")
            continue
        with open(pkl_path, "rb") as f:
            r = pickle.load(f)
        Beta = r["full"].get("Beta")
        if Beta is None:
            print(f"  [skip] {pid} {cond} L{layer}: Beta not saved (rerun run_convo_encoding_interaction_ols.py --overwrite)")
            continue
        sem = np.linalg.norm(Beta[1:1 + NPC_INT], axis=0)
        syn = np.linalg.norm(Beta[1 + NPC_INT:1 + 2 * NPC_INT], axis=0)
        sem_loadings.append(sem)
        syn_loadings.append(syn)
        n_patients_used += 1
    sem_loadings = np.concatenate(sem_loadings)
    syn_loadings = np.concatenate(syn_loadings)
    print(f"  {cond} L{layer}: pooled {len(sem_loadings)} neurons across {n_patients_used} patients")
    return sem_loadings, syn_loadings


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for cond, cond_label in CONDITIONS.items():
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
        for ax, layer, letter in zip(axes, (0, 36), ("A", "B")):
            print(f"\n=== Conversation {cond_label} layer {layer}: pooled PAIRS ===")
            sem_loading, syn_loading = pooled_features(cond, layer)
            features = np.stack([sem_loading, syn_loading], axis=1)
            n_neurons = features.shape[0]

            k = min(24, n_neurons - 1)
            res = pairs_test(features, k=k)

            with open(os.path.join(OUT_ROOT, f"pairs_convo_{cond}_layer{layer}.pkl"), "wb") as f:
                pickle.dump({"angles": res["angles"], "pairs_stat": res["pairs_stat"],
                             "pval": res["pval"], "k": k, "n_neurons": n_neurons}, f)

            bins = np.linspace(0, 90, min(25, n_neurons // 4))
            ax.hist(np.degrees(res["angles"]), bins=bins, color="#8B5FBF", alpha=0.8, density=True,
                    label="observed neurons", zorder=2)
            rng = np.random.default_rng(60 + layer)
            null_example = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
            ax.hist(np.degrees(null_example), bins=bins, color="#C9C9C9", alpha=0.55, density=True,
                    label="uniform null (no clustering)", zorder=1)
            ax.axvline(45, color="black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=3)
            ax.text(0, -0.09, "semantic\nonly", transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=9, color="#3FA79B", fontweight="bold")
            ax.text(90, -0.09, "syntax\nonly", transform=ax.get_xaxis_transform(),
                    ha="right", va="top", fontsize=9, color="#7B5FC4", fontweight="bold")
            ax.text(45, -0.09, "balanced /\nmixed", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color="black")
            ax.set_xlabel("neuron tuning angle (degrees)", labelpad=28)
            ax.set_ylabel("density" if letter == "A" else "")
            ax.set_xlim(0, 90)
            ax.text(-0.08, 1.08, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
            pv = "< 0.0001" if res["pval"] < 0.0001 else f"= {res['pval']:.4f}"
            ax.set_title(f"Conversation {cond_label} layer {layer} (n={n_neurons} neurons)\n"
                         f"PAIRS = {res['pairs_stat']:.3f}   p {pv}   (k={k})", fontsize=11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(fontsize=8, loc="upper right")

        fig.suptitle(f"Conversation-data PAIRS: {cond_label} (pooled across 15 patients)", fontsize=13, y=1.08)
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"pairs_summary_convo_{cond}.{ext}"), bbox_inches="tight", **kw)
        plt.close(fig)
        print(f"\nSaved pairs_summary_convo_{cond}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
