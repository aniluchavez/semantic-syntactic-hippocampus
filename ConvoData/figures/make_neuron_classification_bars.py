"""
Neuron classification by which predictor blocks are significant (Type-III
partial F-tests within each model, ridge_encoding_core.run_ols_three_models'
"block_sig" output), styled after the reference figure:
  M2 (main = word + context): word only / context only / word+context / none
  M3 (full = word + context + interaction): word only / context only /
      interaction only / word+context / word+interaction / context+interaction /
      all three / none

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_neuron_classification_bars.py
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")
FIG_DIR = os.path.join(PROJECT_ROOT, "6_figures")

WORD_C = "#3FA79B"
CONTEXT_C = "#7B5FC4"
INTERACT_C = "#D6559C"
COMBO_C = "#9B7FBF"
NONE_C = "#C9C9C9"


def classify_m2(semantic, syntax):
    n = len(semantic)
    labels = np.full(n, "none", dtype=object)
    labels[semantic & ~syntax] = "semantic only"
    labels[~semantic & syntax] = "syntax only"
    labels[semantic & syntax] = "semantic+syntax"
    return labels


def classify_m3(semantic, syntax, interaction):
    n = len(semantic)
    labels = np.full(n, "none", dtype=object)
    labels[semantic & ~syntax & ~interaction] = "semantic only"
    labels[~semantic & syntax & ~interaction] = "syntax only"
    labels[~semantic & ~syntax & interaction] = "interaction only"
    labels[semantic & syntax & ~interaction] = "semantic+syntax"
    labels[semantic & ~syntax & interaction] = "semantic+interaction"
    labels[~semantic & syntax & interaction] = "syntax+interaction"
    labels[semantic & syntax & interaction] = "all"
    return labels


def draw_m2(ax, labels, title):
    order = ["semantic only", "syntax only", "semantic+syntax", "none"]
    colors = [WORD_C, CONTEXT_C, COMBO_C, NONE_C]
    counts = [int((labels == cat).sum()) for cat in order]
    bars = ax.bar(order, counts, color=colors, edgecolor="none")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + max(counts) * 0.02, str(c),
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("number of neurons")
    ax.set_title(title, fontsize=12)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(top=max(counts) * 1.18)


def draw_m3(ax, labels, title):
    order = ["semantic only", "syntax only", "interaction only", "semantic+syntax",
             "semantic+interaction", "syntax+interaction", "all", "none"]
    colors = [WORD_C, CONTEXT_C, INTERACT_C, COMBO_C, "#6E9FBF", "#BF6FA0", "#5B4A8A", NONE_C]
    counts = [int((labels == cat).sum()) for cat in order]
    bars = ax.bar(order, counts, color=colors, edgecolor="none")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + max(counts) * 0.02, str(c),
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("number of neurons")
    ax.set_title(title, fontsize=12, color="#C4207A")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(top=max(counts) * 1.18)


def main():
    for layer in (0, 36):
        with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
            r = pickle.load(f)

        m2 = classify_m2(r["main"]["block_sig"]["word"], r["main"]["block_sig"]["context"])
        m3 = classify_m3(r["full"]["block_sig"]["word"], r["full"]["block_sig"]["context"],
                          r["full"]["block_sig"]["interaction"])

        fig, axes = plt.subplots(2, 1, figsize=(6.5, 9))
        draw_m2(axes[0], m2, f"main model: semantic + syntax  (podcast layer {layer})")
        draw_m3(axes[1], m3, f"full model: semantic + syntax + interaction  (podcast layer {layer})")
        fig.tight_layout()

        for ext in ("png", "pdf", "svg"):
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(os.path.join(FIG_DIR, f"neuron_classification_layer{layer}.{ext}"), **kw)
        plt.close(fig)
        print(f"Saved neuron_classification_layer{layer}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
