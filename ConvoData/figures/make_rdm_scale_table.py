"""
Summary table figure of the semantic-vs-syntax RDM scale/reliability/correlation
values discussed for the podcast and Jabberwocky stimuli:
  - raw cosine-distance stats (mean/std/min/median/max) from compare_rdm_scales.py
  - split-half reliability (Spearman-Brown corrected) from
    rdm_reliability_correction.py / run_podcast_rsa.py's split_half_reliability
  - semantic-vs-syntax RDM Spearman correlation (same sampled word pairs,
    computed ad hoc - not saved by an existing script)

Values are hardcoded from those scripts' most recent runs (see docstring
numbers below); rerun the source scripts and update this table if embeddings
or sampling seed change.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u figures/make_rdm_scale_table.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

PINK = "#D6336C"    # semantic
PURPLE = "#6741D9"  # syntax
PINK_BG = "#FBE4EC"
PURPLE_BG = "#EDE7FB"
HEADER_BG = "#2B2D42"

# (stimulus, layer, type, mean, std, min, median, max, reliability, sem_syn_rho)
# sem_syn_rho is shared across the semantic/syntax row-pair for a given stimulus+layer
ROWS = [
    ("Podcast",      0,  "semantic", 0.9881, 0.1233, 0.0002, 0.9969, 1.9997, 0.309, 0.050),
    ("Podcast",      0,  "syntax",   0.6946, 0.2722, 0.0000, 0.7094, 1.2102, 0.852, 0.050),
    ("Podcast",      36, "semantic", 0.9493, 0.0827, 0.0139, 0.9600, 1.5759, 0.747, 0.273),
    ("Podcast",      36, "syntax",   0.5723, 0.1427, 0.0000, 0.5794, 0.9877, 0.934, 0.273),
    ("Jabberwocky",  0,  "semantic", 0.9935, 0.0988, 0.0005, 1.0000, 1.9973, 0.226, 0.076),
    ("Jabberwocky",  0,  "syntax",   0.7276, 0.2523, 0.0000, 0.7483, 1.2078, 0.832, 0.076),
    ("Jabberwocky",  36, "semantic", 0.9602, 0.0936, 0.0084, 1.0000, 1.2303, 0.831, 0.251),
    ("Jabberwocky",  36, "syntax",   0.6048, 0.1404, 0.0000, 0.6130, 1.0542, 0.925, 0.251),
]

COL_LABELS = ["Stimulus", "Layer", "Type", "mean", "std", "min", "median", "max",
              "reliability", "sem↔syn ρ"]


def main():
    n_rows = len(ROWS)
    fig, ax = plt.subplots(figsize=(11, 0.55 * n_rows + 1.2))
    ax.axis("off")

    cell_text = []
    for stim, layer, typ, mean, std, mn, med, mx, rel, rho in ROWS:
        cell_text.append([
            stim, f"L{layer}", typ, f"{mean:.4f}", f"{std:.4f}", f"{mn:.4f}",
            f"{med:.4f}", f"{mx:.4f}", f"{rel:.3f}", f"{rho:.3f}",
        ])

    tbl = ax.table(cellText=cell_text, colLabels=COL_LABELS, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)

    n_cols = len(COL_LABELS)
    for c in range(n_cols):
        cell = tbl[0, c]
        cell.set_facecolor(HEADER_BG)
        cell.set_text_props(color="white", weight="bold")

    for r, row in enumerate(ROWS, start=1):
        typ = row[2]
        bg = PINK_BG if typ == "semantic" else PURPLE_BG
        fg = PINK if typ == "semantic" else PURPLE
        for c in range(n_cols):
            cell = tbl[r, c]
            cell.set_facecolor(bg)
            if c == 2:
                cell.set_text_props(color=fg, weight="bold")
        # merge stimulus+layer visual grouping: blank repeated stimulus/layer labels
        if r > 1 and ROWS[r - 2][0] == row[0] and ROWS[r - 2][1] == row[1]:
            tbl[r, 0].get_text().set_text("")
            tbl[r, 1].get_text().set_text("")
            tbl[r, 9].get_text().set_text("")

    ax.set_title("Semantic vs syntax GPT-2 RDM summary\n"
                  "(cosine-distance scale, split-half reliability, cross-RDM correlation)",
                  fontsize=13, pad=14)
    fig.tight_layout()

    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"rdm_scale_summary_table.{ext}"), **kw)
    plt.close(fig)
    print(f"Saved rdm_scale_summary_table.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
