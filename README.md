# semantic-syntactic-hippocampus

Analysis code for a study of how human hippocampal neurons encode the **meaning** (semantics) and
**structure** (syntax) of words during natural language.

Single neurons were recorded from the hippocampus of epilepsy patients implanted with depth
electrodes while they listened to a narrative podcast, listened to Jabberwocky sentences (real
sentence structure with nonsense content words), and took part in natural conversation. Each word
was described with GPT-2-large embeddings that were split into a syntactic part and a semantic part,
at two levels:

- **Lexical** (layer 0): the word on its own.
- **Compositional** (layer 36): the word in its sentence context.

We then asked whether single neurons and the population encode these embeddings, whether
semantics and syntax combine nonlinearly in single neurons, and whether the population shares
a representational geometry with each embedding space.

> **No patient data are included** (see [Data](#data)). A small **simulated dataset** with known
> ground truth is provided so the code can be run end to end ([Demo](#demo)).

---

## Contents

- [System requirements](#system-requirements)
- [Installation guide](#installation-guide)
- [Demo](#demo)
- [Instructions for use](#instructions-for-use)
  - [Reproducing the results in the manuscript](#reproducing-the-results-in-the-manuscript)
- [Pipeline overview](#pipeline-overview)
- [Repository layout](#repository-layout)
- [1. Semantic and syntactic embeddings](#1-semantic-and-syntactic-embeddings)
- [2. Neural data: firing rates and spike counts](#2-neural-data-firing-rates-and-spike-counts)
- [3. Embedding validation (purification check)](#3-embedding-validation-purification-check)
- [4. Single-neuron encoding](#4-single-neuron-encoding)
- [5. Semantic × syntactic interactions](#5-semantic--syntactic-interactions)
- [6. Representational similarity analysis (RSA)](#6-representational-similarity-analysis-rsa)
- [7. Mixed selectivity (PAIRS)](#7-mixed-selectivity-pairs)
- [8. Words vs non-words](#8-words-vs-non-words)
- [9. Figures](#9-figures)
- [Software](#software)
- [Data](#data)
- [Notebook outputs](#notebook-outputs)
- [License](#license)

---

## System requirements

**Operating system.** Tested on Linux (Red Hat Enterprise Linux 9.7). The embedding scripts were
originally run on macOS (Apple Silicon). Other operating systems have not been tested.

**Hardware.** The demo runs on a standard CPU with under 2 GB of RAM. The full analyses were run
on a computing cluster: the Poisson encoding models use a GPU when one is available (PyTorch CUDA)
and otherwise run on the CPU, more slowly.

**Software.** Python 3.12. Package versions used for the reported results are pinned in
[`requirements.txt`](requirements.txt). The demo needs only a subset, pinned in
[`requirements-demo.txt`](requirements-demo.txt):

| Package | Version |
|---|---|
| numpy | 2.4.4 |
| scipy | 1.17.1 |
| pandas | 3.0.2 |
| scikit-learn | 1.8.0 |
| torch | 2.10.0 |
| h5py | 3.16.0 |
| matplotlib | 3.10.8 |

The full pipeline also uses statsmodels 0.14.6, Hugging Face Transformers 5.5.4 (GPT-2-large),
spaCy 3.8.14, benepar 0.2.0, SuPar 1.1.4, wordfreq 3.1.1, seaborn 0.13.2 and matplotlib-venn 1.1.2.

## Installation guide

```
git clone https://github.com/aniluchavez/semantic-syntactic-hippocampus.git
cd semantic-syntactic-hippocampus
python3 -m venv .venv && source .venv/bin/activate

# demo only (CPU build of PyTorch)
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
pip install -r requirements-demo.txt

# or the full analysis environment
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Typical install time for the demo environment: about 1 minute (measured: 42 s on a clean virtual
environment). The full environment is larger, and the GPT-2-large weights (about 3 GB) are
downloaded on first use.

## Demo

There are two demos. Both use **simulated** inputs only, so no patient or stimulus data are needed.

| Demo | What it shows | Run time (CPU) |
|---|---|---|
| A. Analyses (`demo/run_demo.py`) | Encoding, interaction test and RSA on simulated neurons with known ground truth | ~40 s |
| B. Embeddings (`demo/embedding_demo.py`) | How the semantic and syntactic embeddings are made from text | ~20 s after models are downloaded |

### A. Analyses on simulated neurons

The analysis demo uses the same functions as the real analyses, on a **simulated** dataset in
[`demo/data/demo_dataset.npz`](demo/data):

- 1,200 words with durations
- lexical and compositional semantic and syntactic embeddings (32 dimensions each), generated from
  hidden "meaning" and "structure" factors
- 40 simulated neurons whose ground truth is known: 10 tuned to meaning, 10 to structure, 10 to
  the interaction of meaning and structure, and 10 untuned

**Run it** from the repository root:

```
python3 demo/make_demo_data.py   # optional: regenerates demo/data/demo_dataset.npz (fixed seed)
python3 demo/run_demo.py
```

**What it runs.**

1. **Poisson ridge encoding with duration control** (`ConvoData/run_podcast_poisson_encoding.py`):
   which neurons encode each embedding, tested against a circular-shift null.
2. **Semantic × syntactic interaction test** (`ConvoData/ridge_encoding_core.run_ols_three_models`):
   whether interaction terms explain firing beyond the main effects (nested F-test, adjusted R²).
3. **Representational similarity analysis** (`ConvoData/run_podcast_rsa.run_rsa`): correlation
   between the embedding and neural dissimilarity matrices as neurons are added, with a shuffle null.

**Expected output.** The full printed output is in
[`demo/expected_output.txt`](demo/expected_output.txt), and a summary table is written to
`demo/output/demo_summary.csv`. In brief:

| Analysis | Expected result |
|---|---|
| Encoding | Neurons tuned to meaning are mostly detected by the semantic embeddings and those tuned to structure by the syntactic embeddings, with more detected at the compositional than the lexical level (e.g. compositional semantic: 8 of 10 meaning neurons; compositional syntax: 7 of 10 structure neurons) |
| Interaction | Interactions are significant in exactly the 10 interaction neurons and in none of the other 30, at both levels |
| RSA | Embedding–neural correlations are above the shuffle null and grow with the number of neurons |

**Expected run time:** about 40 seconds on a standard CPU (measured: 38–42 s on an Intel Xeon Gold
6348, no GPU). The demo uses reduced settings (10 PCs, 40 circular shifts, fewer RSA repeats); the
real analyses use the defaults in each script.

### B. Semantic and syntactic embeddings from text

`demo/embedding_demo.py` runs the embedding pipeline (Section 1) on three made-up sentences, with a
vocabulary pool built from 400 template-generated sentences. For each sentence it parses the
sentence, generates syntax-matched variants (every word swapped for a word with the same part of
speech, dependency relation and morphology), keeps variants with the same dependency tree, embeds
the original and the variants with GPT-2, and splits each word's embedding into a syntactic part
(mean over variants) and a semantic part (the remainder).

```
pip install -r requirements.txt && python -m spacy download en_core_web_lg   # full environment
python3 demo/embedding_demo.py                 # GPT-2 large, layers 0 and 36 (as in the paper)
python3 demo/embedding_demo.py --model gpt2    # small GPT-2, layers 0 and 12 (smaller download)
```

**Expected output** ([`demo/expected_output_embeddings.txt`](demo/expected_output_embeddings.txt)):
each sentence's parse, three of its syntax-matched variants (for example, *The old farmer opened the
window.* gives *The tall letter heard the doctor.*), and the share of each embedding carried by its
syntactic part. The embeddings are saved to `demo/output/demo_embeddings.npz`.

**Expected run time:** about 20 seconds on a CPU (measured: 20 s, Intel Xeon Gold 6348; 25 s with
a GPU), plus a one-time download of GPT-2 large (about 3 GB), the spaCy model and the SuPar parser.
GPT-2 large needs about 9 GB of RAM; use `--model gpt2` on smaller machines.

## Instructions for use

To run the analyses on your own data, provide the same inputs the demo uses:

| Input | Shape | Used by |
|---|---|---|
| Word embeddings (semantic and syntactic, each layer) | words × dimensions | all analyses |
| Spike counts per word window | words × neurons | Poisson encoding |
| Firing rates per word window | words × neurons | OLS interaction test, RSA |
| Word durations | words | duration control |

Embeddings are produced from a transcript with the pipeline in
[Section 1](#1-semantic-and-syntactic-embeddings), and counts and rates with
[Section 2](#2-neural-data-firing-rates-and-spike-counts). The analysis functions can then be called
directly, as in `demo/run_demo.py`, or through the full scripts in `ConvoData/`. The full scripts
read inputs from absolute paths set near the top of each file (`PROJECT_ROOT`, `ROOT`, `CSV_DIR`);
edit those to point to your data.

### Reproducing the results in the manuscript

Patient data are not public, so these steps need the original data files. Run from `ConvoData/`
unless noted. The `.sbatch` files hold the exact commands used on the cluster.

| Result | Scripts (in order) | Figure script |
|---|---|---|
| Semantic and syntactic embeddings, podcast | `batch01_podcast_no_benepar.py` (repository root), then CSV conversion and X − X̄ (Section 1); all layers: `embed_podcast_all_layers.py` | `6_figures/make_fig2A_decomposition.py` |
| Embedding validation (purification check) | `batch04_figure3_test_s1_fullX_and_Xbar_layer36.py` (root), `purification_check_layers.py` | same scripts |
| Encoding proportions, podcast (lexical and compositional) | `run_podcast_poisson_encoding.py --variant durint --emb {semantic,syntax}:{0,36}` (`rerun_podcast_poisson_durint.sbatch`); Gaussian version: `run_gaussian_durint.py --dataset podcast --emb {semantic,syntax}:{0,36}` | `make_encoding_figures_durint.py` |
| Encoding, conversation and Jabberwocky | `run_convo_jabber_poisson.py` (`run_convo_jabber_poisson.sbatch`) | `make_encoding_figures_durint.py` |
| Semantic × syntactic interactions | `run_podcast_encoding_interaction_ols.py`, `run_podcast_interaction_ols_tvalues.py`, `beta_null_permtest_podcast.py`; conversation: `run_convo_encoding_interaction_ols.py` | `make_adj_r2_swarm_podcast*.py`, `make_beta_magnitude_bars*.py`, `make_sankey_m2_m3_tvalues.py` |
| RSA, podcast and Jabberwocky | `rsa_full_population_permtest.py` (full-population ρ and permutation p), `run_podcast_rsa.py`, `run_jabberwocky_rsa.py` (neuron decimation) | `make_podcast_rsa_4panel.py`, `make_jabberwocky_rsa_4panel.py` |
| RSA controls | `rsa_position_control.py`, `syntactic_rdm_explained.py`, `rsa_semantic_l0_repeat_paired_test.py` | `plot_syntactic_rdm_explained.py` |
| MDS examples | `make_podcast_mds_decimation.py --set 4`, `make_gpt_sem_syn_mds.py` | same scripts |
| Layer robustness (layer 24, all layers) | `run_podcast_layer24_durint.sbatch`, `run_podcast_layers_durint.sbatch`, `run_podcast_rsa_layers.py --layers 24` | `make_layer_sweep_figure.py` |
| Mixed selectivity (PAIRS) | `pairs_analysis.py`, `pairs_convo_analysis.py`, `pairs_jabberwocky_analysis.py` | `make_pairs_summary_figure.py` |
| Words vs non-words | `reproduce_fig1d_franch.py`, `word_vs_nonword_duration_control.py`, `decode_word_vs_nonword_franch.py` | `make_word_nonword_psth.py`, `make_word_vs_nonword_figure.py` |

---

## Pipeline overview

```
stimulus / transcripts ──► parse + syntax-matched rewrites ──► GPT-2-large embeddings (layers 0 … 36)
                                                                │
                                         original X  ──►  syntactic X̄ (mean over rewrites)
                                                     ──►  semantic  X − X̄
                                                                │
spikes ──► word-locked windows ──► firing rates / spike counts ─┤
                                                                ▼
                     encoding (Poisson / Gaussian ridge, OLS interaction models)
                     RSA (embedding RDM vs neural RDM, neuron decimation, permutation nulls)
                     PAIRS (mixed selectivity), word vs non-word tests and decoding
                                                                │
                                                                ▼
                                                             figures
```

## Repository layout

| Path | What it holds |
|---|---|
| `batch01_*.py`, `batch02_get_csv.ipynb`, `batch03_get_emb.m` | Podcast embedding pipeline (original scripts) |
| `batch04_figure3_test_s1_fullX_and_Xbar_layer36.{py,m}` | Purification check, Caucheteux et al. (2021) Fig. 3 |
| `build_podcast_fasttext_vectors.py` | fastText word vectors for the decoding target |
| `ConvoData/` | All main analyses (Python): embeddings for conversation and Jabberwocky, rates and counts, encoding, interactions, RSA, PAIRS, word/non-word, figure scripts |
| `ConvoData/ridge_encoding_core.py` | Shared core: ridge encoding, OLS three-model interaction test, CV R² |
| `ConvoData/*.sbatch`, `*.sh` | SLURM job scripts for the cluster runs |
| `1_ANALYSES_encoding_ridge/`, `1_ANALYSES_RSA/` | Original MATLAB versions of encoding and RSA (superseded by the Python ports in `ConvoData/`) |
| `6_figures/` | Schematic and stimulus figure scripts |
| `figure1_glass_brain/` | Electrode-location glass-brain figure |
| `tools/` | Repository utilities (notebook output stripping) |

All reported analyses were run in Python. The MATLAB scripts are kept for reference.

---

## 1. Semantic and syntactic embeddings

Following Caucheteux et al. (2021), each sentence is parsed and rewritten into many
**syntax-matched variants**: new sentences with the same constituency and dependency structure but
different words. Every word's GPT-2-large activation is extracted for the original sentence and for
each variant.

- **Syntactic embedding (X̄):** the mean activation across the syntax-matched variants. It keeps
  what the structure determines and averages out word meaning.
- **Semantic embedding (X − X̄):** the residual of the original activation after removing the
  syntactic part.

| Script | Stimulus |
|---|---|
| `batch01_semantic_syntax5_gpt2large.py`, `batch01_podcast_no_benepar.py` | Podcast |
| `ConvoData/run_convo_semantic_syntax_embeddings.py` | Conversation transcripts (per patient) |
| `ConvoData/run_jabberwocky_embeddings.py`, `run_jabberwocky_fcfd_hybrid.py`, `run_yfx_hybrid_embedding.py`, `rerun_jabberwocky_corrected.py`, `align_jabberwocky_podcast.py` | Jabberwocky (canonical stimulus, patient-specific hybrids, corrected tags) |
| `ConvoData/embed_podcast_all_layers.py` | Podcast embeddings at every layer (0–36) for the layer sweep |
| `ConvoData/postprocess_npy_to_csv.py`, `postprocess_jabberwocky_npy_to_csv.py` | Convert to CSV, compute the semantic residual, drop punctuation |
| `ConvoData/benepar_complexity_metrics.py` | Constituency-parse complexity metrics |

## 2. Neural data: firing rates and spike counts

Spikes from hippocampal single and multi-units are aligned to word onsets from the transcripts.

- **Rates** (spikes/s) in a word window starting 80 ms after onset, used by the Gaussian/OLS
  models and RSA.
- **Counts** for Poisson models, with fixed-window variants for duration controls.

| Script | Purpose |
|---|---|
| `ConvoData/build_podcast_counts.py` | Podcast word-locked spike counts (528 units, 16 patients) |
| `ConvoData/add_yfx_podcast_rates.py` | Podcast rates for one patient after correcting its transcript–spike clock offset |
| `ConvoData/generate_listen_speak_windows.py`, `spike_rates.py` | Conversation windows (listening vs speaking) and rates |
| `ConvoData/generate_jabberwocky_windows.py`, `jabberwocky_spike_rates.py`, `build_jabberwocky_pooled_rates.py` | Jabberwocky windows, rates and pooled matrices |

## 3. Embedding validation (purification check)

Linear decoders test that the syntactic embedding keeps syntax but loses meaning. Part of speech
and syntactic tree depth should be decodable from both the original and the syntactic embedding.
Word frequency and fastText word vectors should be decodable from the original but much less from
the syntactic embedding.

- `batch04_figure3_test_s1_fullX_and_Xbar_layer36.py`: layer 36.
- `ConvoData/purification_check_layers.py`: any layer.

## 4. Single-neuron encoding

For each neuron, firing is regressed on the top principal components of one embedding type
(lexical or compositional, semantic or syntactic). Significance is tested against null models.

| Script | Model |
|---|---|
| `ConvoData/run_podcast_poisson_encoding.py` | **Main model.** Poisson ridge on spike counts with a duration control (log word duration and PC × log-duration terms, "durint"). Penalized IRLS in PyTorch, cross-validated λ, shuffle and circular-shift nulls |
| `ConvoData/run_gaussian_durint.py` | Gaussian ridge with the same duration control |
| `ConvoData/run_convo_jabber_poisson.py` | Poisson durint for conversation (listening, speaking) and Jabberwocky |
| `ConvoData/run_podcast_poisson_matched.py`, `gaussian_ridge_null_comparison.py` | Model and null comparisons |
| `ConvoData/run_podcast_ridge_encoding.py`, `run_all_ridge_encoding.py`, `run_jabberwocky_ridge_encoding.py` | Original Gaussian ridge encoding (podcast, conversation, Jabberwocky) |
| `ConvoData/add_cv_r2_*.py` | Add cross-validated R² to saved results |

Layer robustness (layer 24 and the full 0–36 sweep) uses the same models through the
`run_podcast_layer*_durint.sbatch` jobs, plotted by `make_layer_sweep_figure.py`.

## 5. Semantic × syntactic interactions

Tests whether semantics and syntax combine nonlinearly in single neurons. All three models use
3 semantic and 3 syntactic PCs:

1. **Main:** semantic PCs + syntactic PCs.
2. **Interaction:** the 9 semantic × syntactic products, each residualized against the main
   effects and re-standardized.
3. **Full:** main effects + residualized interactions.

The models are compared with adjusted R², nested F-tests (full vs main) and Type-III partial F-tests
for each predictor block.

| Script | Purpose |
|---|---|
| `ConvoData/ridge_encoding_core.py` (`run_ols_three_models`) | OLS three-model test |
| `ConvoData/run_podcast_encoding_interaction_ols.py`, `run_convo_encoding_interaction_ols.py` | Podcast and conversation runs |
| `ConvoData/run_podcast_interaction_ols_tvalues.py` | Coefficient t values and block partial F statistics for each neuron |
| `ConvoData/beta_null_permtest_podcast.py` | Null-corrected coefficient magnitudes |
| `ConvoData/run_*_encoding_interaction.py` | Ridge-regularized version of the same test |

## 6. Representational similarity analysis (RSA)

Representational dissimilarity matrices (cosine distance) are built for each embedding and for the
neural population (unit-normalized firing-rate vectors), then compared with Spearman correlation.

| Script | Purpose |
|---|---|
| `ConvoData/run_podcast_rsa.py`, `run_jabberwocky_rsa.py` | RSA versus number of neurons (decimation) with a shuffle null |
| `ConvoData/rsa_full_population_permtest.py` | Full-population permutation test |
| `ConvoData/run_podcast_rsa_layers.py` | RSA at any GPT-2 layer |
| `ConvoData/rsa_position_control.py`, `rsa_centering_check.py` | Control for word position in the sentence |
| `ConvoData/syntactic_rdm_explained.py`, `plot_syntactic_rdm_explained.py` | What organizes each embedding RDM (position, part of speech, relation, word identity) |
| `ConvoData/rsa_semantic_l0_exclude_repeats.py`, `rsa_semantic_l0_repeat_paired_test.py` | Repeated-word control for the lexical semantic RSA |
| `ConvoData/rsa_wordlevel_check.py`, `rsa_compare_syntax_semantics.py` | Word-level scalar control; semantic vs syntactic RSA comparison |
| `ConvoData/rdm_reliability_correction.py`, `compare_rdm_scales.py` | RDM scale and reliability |
| `ConvoData/make_podcast_mds_decimation.py`, `make_gpt_sem_syn_mds.py`, `make_podcast_mds_lexical.py` | Word-level MDS illustrations (embedding vs neural geometry) |

## 7. Mixed selectivity (PAIRS)

Tests whether neurons form separate semantic-only and syntax-only categories or one mixed
population, using the Projection Angle Index of Response Similarity (Raposo, Kaufman & Churchland,
2014).

- `ConvoData/pairs_analysis.py`: podcast.
- `ConvoData/pairs_convo_analysis.py`: conversation.
- `ConvoData/pairs_jabberwocky_analysis.py`: Jabberwocky.
- `ConvoData/pairs_decoding_analysis.py`, `pairs_decoding_multipc_analysis.py`: decoding-axis versions.

## 8. Words vs non-words

Compares hippocampal responses to real podcast words and Jabberwocky non-words in the patients who
heard both in the same session, following Franch et al. (2026).

| Script | Purpose |
|---|---|
| `ConvoData/reproduce_fig1d_franch.py`, `add_yfp_fig1d.py` | Reproduction of the published single-neuron result |
| `ConvoData/word_vs_nonword_duration_control.py`, `word_nonword_matched_test.py`, `word_nonword_glm_interaction.py`, `word_nonword_fixed_windows.py`, `word_vs_nonword_count_matched.py`, `word_nonword_relaxed_matching.py` | Duration, sample-size and window controls |
| `ConvoData/word_vs_nonword_no_function.py`, `word_nonword_function_control.py`, `word_nonword_vocab_nonwords.py` | Function-word and vocabulary controls |
| `ConvoData/word_vs_nonword_drift_null.py`, `word_nonword_rate_baseline.py` | Recording-drift nulls |
| `ConvoData/decode_word_vs_nonword*.py`, `decode_word_nonword_*.py`, `decode_final_content_vs_nonwords.py`, `decode_collab_methods.py` | Population decoding (linear SVM) |
| `ConvoData/single_neuron_word_vs_nonword.py`, `find_word_evoked_example_units.py`, `make_word_nonword_psth.py` | Single-neuron tests and PSTHs |

## 9. Figures

Figure scripts are named `make_*.py`. They read saved results and write PDF/PNG/SVG with editable
text (TrueType fonts) to a figures folder.

- **Encoding:** pie charts and Venn diagrams of encoding proportions (`make_*encoding_figure*.py`).
- **Interaction:** adjusted R² strip plots (`make_adj_r2_swarm_*.py`), coefficient magnitudes
  (`make_beta_*.py`), neuron classification and Sankey diagrams (`make_neuron_classification_bars.py`,
  `make_sankey_*.py`).
- **RSA:** scaling panels (`make_*_rsa_4panel.py`).
- **PSTHs:** `make_*_psth*.py`.
- **Schematics:** `6_figures/`.
- **Electrode locations:** `figure1_glass_brain/`.

---

## Software

See [System requirements](#system-requirements). Most scripts were run as
`conda run -n gpt2_embed --no-capture-output python3 -u <script>.py`, with larger jobs submitted via
the `.sbatch` files.

## Data

Patient data are not included and must not be committed. The `.gitignore` is a whitelist that
tracks only code files (`.py`, `.m`, `.ipynb`, `.sh`, `.sbatch`), the requirements files, this
README and the simulated demo dataset. Neural recordings, firing-rate and count
matrices, conversation transcripts, stimulus text, embeddings, result files, figures and logs all
stay out of the repository. Conversation transcripts contain protected health information and must
never be added.

## Notebook outputs

Notebook outputs are stripped automatically at commit time by `tools/strip_ipynb_outputs.py`, so no
printed data reaches the repository. After cloning, enable the filter with:

```
git config filter.stripoutputs.clean "python3 tools/strip_ipynb_outputs.py"
git config filter.stripoutputs.smudge cat
```

## License

This code is released under the [Apache License 2.0](LICENSE).
