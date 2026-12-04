"""
Summary table figure for the conversation-data semantic x syntax three-model
interaction encoding test (run_convo_encoding_interaction.py --nPC_int 3,
ridge_encoding_core.run_ridge_encoding_three_models), aggregated from
ConvoDATAS/EncodingInteractionResults/summary.csv (60 runs: 15 patients x
{self,other} x {layer0,layer36}).

Top table: aggregate % significant (main/interact/full) overall, by
condition, by layer. Bottom table: per-patient breakdown sorted by main
descending, flagging the PTYFS_task### outlier.

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u interactions/make_convo_interaction_summary_table.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY_PATH = "/scratch/aniluchavez/ConvoDATAS/EncodingInteractionResults/summary.csv"
FIG_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/6_figures"

HEADER_BG = "#2B2D42"
MODEL_COLOR = {"main": "#2A4BB8", "interact": "#C97A1E", "full": "#1E8A4C"}
AGG_BG = "#EFEFF7"
OUTLIER_BG = "#FBE0E0"
NORMAL_BG = "#F2F2F2"


def main():
    df = pd.read_csv(SUMMARY_PATH)
    n_runs = len(df)

    agg_rows = []
    overall = df[["pct_sig_main", "pct_sig_interact", "pct_sig_full"]].mean()
    agg_rows.append(("Overall", f"n={n_runs}", *overall.round(1)))
    for cond, sub in df.groupby("condition"):
        m = sub[["pct_sig_main", "pct_sig_interact", "pct_sig_full"]].mean()
        agg_rows.append((f"condition={cond}", f"n={len(sub)}", *m.round(1)))
    for layer, sub in df.groupby("layer"):
        m = sub[["pct_sig_main", "pct_sig_interact", "pct_sig_full"]].mean()
        agg_rows.append((f"layer={layer}", f"n={len(sub)}", *m.round(1)))

    pt = df.groupby("patient_ID")[["pct_sig_main", "pct_sig_interact", "pct_sig_full"]].mean().round(1)
    pt = pt.sort_values("pct_sig_main", ascending=False)

    n_agg = len(agg_rows)
    n_pt = len(pt)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 0.5 * n_agg + 0.42 * n_pt + 3.2),
                                    gridspec_kw={"height_ratios": [n_agg, n_pt + 1.4]})
    ax1.axis("off")
    ax2.axis("off")

    col1_labels = ["Group", "n", "% sig\nmain", "% sig\ninteract", "% sig\nfull"]
    cell_text1 = [[g, n, f"{a:.1f}%", f"{b:.1f}%", f"{c:.1f}%"] for g, n, a, b, c in agg_rows]
    tbl1 = ax1.table(cellText=cell_text1, colLabels=col1_labels, loc="center", cellLoc="center",
                      bbox=[0, 0, 1, 1])
    tbl1.auto_set_font_size(False)
    tbl1.set_fontsize(10)
    for c in range(len(col1_labels)):
        tbl1[0, c].set_facecolor(HEADER_BG)
        tbl1[0, c].set_text_props(color="white", weight="bold")
    for r in range(1, n_agg + 1):
        for c in range(len(col1_labels)):
            tbl1[r, c].set_facecolor(AGG_BG)
        tbl1[r, 2].set_text_props(color=MODEL_COLOR["main"], weight="bold")
        tbl1[r, 3].set_text_props(color=MODEL_COLOR["interact"], weight="bold")
        tbl1[r, 4].set_text_props(color=MODEL_COLOR["full"], weight="bold")
    ax1.set_title("Conversation-data semantic x syntax interaction encoding (nPC=3)\n"
                   "15 patients x {self,other} x {layer0,layer36} = 60 runs, mean % neurons significant",
                   fontsize=13, pad=10)

    col2_labels = ["Patient", "% sig main", "% sig interact", "% sig full"]
    cell_text2 = [[p, f"{a:.1f}%", f"{b:.1f}%", f"{c:.1f}%"] for p, (a, b, c) in pt.iterrows()]
    tbl2 = ax2.table(cellText=cell_text2, colLabels=col2_labels, loc="center", cellLoc="center",
                      bbox=[0, 0, 1, 1])
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(9.5)
    for c in range(len(col2_labels)):
        tbl2[0, c].set_facecolor(HEADER_BG)
        tbl2[0, c].set_text_props(color="white", weight="bold")
    for r, patient_ID in enumerate(pt.index, start=1):
        is_outlier = patient_ID == "PTYFS_task###"
        bg = OUTLIER_BG if is_outlier else NORMAL_BG
        for c in range(len(col2_labels)):
            tbl2[r, c].set_facecolor(bg)
        if is_outlier:
            tbl2[r, 0].set_text_props(weight="bold")
            tbl2[r, 0].get_text().set_text(patient_ID + "  (outlier)")
    ax2.set_title("Per-patient mean % significant (sorted by main effect, descending)",
                   fontsize=12, pad=8)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"convo_interaction_summary_table.{ext}"), **kw)
    plt.close(fig)
    print(f"Saved convo_interaction_summary_table.{{png,pdf,svg}} to {FIG_DIR}")


if __name__ == "__main__":
    main()
