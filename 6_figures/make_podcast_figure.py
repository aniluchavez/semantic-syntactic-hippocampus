"""
Recreates the reference figure (waveform+spectrogram+cell rasters, but here
word-level rate panels since no audio/ms-resolution spikes are available)
for the podcast sentence "So I get a phone call from my mom"
(sentence_id=1, word_meta rows 8-16), using hpc_rates498.mat
(single patient, 498 hippocampal neurons, word-aligned rates).
"""
import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
RATES_PATH = os.path.join(PROJECT_ROOT, "hpc_rates498.mat")
OUT_PATH = "/tmp/claude-1009/-scratch-aniluchavez/2f49e89c-647c-49ee-8f71-a191b980496e/scratchpad/podcast_sentence_figure.png"

WORDS = ["So", "I", "get", "a", "phone", "call", "from", "my", "mom"]
COL_START, COL_END = 8, 17  # word_meta rows 8..16 inclusive -> rates columns

with h5py.File(RATES_PATH, "r") as f:
    seg = f["rates"][:, COL_START:COL_END]  # shape (498 neurons, 9 words)

n_neurons, n_words = seg.shape
assert n_words == len(WORDS)

# pick 5 neurons with the most visible modulation across this word span
variance = seg.var(axis=1)
top5 = np.argsort(variance)[::-1][:5]
top5 = np.sort(top5)  # keep a stable display order

fig, axes = plt.subplots(
    len(top5), 1, figsize=(7, 6), sharex=True,
    gridspec_kw={"hspace": 0.15},
)

x = np.arange(n_words)
for ax, neuron_idx in zip(axes, top5):
    rates_word = seg[neuron_idx]
    ax.step(x, rates_word, where="mid", color="#4C72B0", lw=1.8)
    ax.fill_between(x, rates_word, step="mid", color="#4C72B0", alpha=0.15)
    ax.set_ylabel(f"cell {neuron_idx}", rotation=0, ha="right", va="center", fontsize=9)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

axes[-1].set_xticks(x)
axes[-1].set_xticklabels(WORDS, fontsize=10)
axes[-1].set_xlabel("word")
fig.suptitle('"So I get a phone call from my mom" — word-aligned firing rate\n'
             "(single patient, hippocampus; 5 of 498 recorded neurons)", fontsize=10)

fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT_PATH, dpi=200)
print("saved", OUT_PATH)
print("selected neuron indices:", top5.tolist())
