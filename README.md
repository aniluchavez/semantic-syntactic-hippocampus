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

**Hardware.** Demo A runs on a standard CPU with under 2 GB of RAM. Demo B (GPT-2 large) needs
about 9 GB of RAM. The full analyses were run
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
| seaborn | 0.13.2 |
| matplotlib-venn | 1.1.2 |

The full pipeline also uses statsmodels 0.14.6, Hugging Face Transformers 5.5.4 (GPT-2-large),
spaCy 3.8.14, benepar 0.2.0, SuPar 1.1.4 and wordfreq 3.1.1.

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
| A. Analyses and figures (`demo/run_demo.py`, `demo/make_demo_figures.py`) | Encoding, interaction test, PAIRS, RSA and purification check on simulated neurons with known ground truth, plotted with the paper's own figure scripts | ~2.5 min |
| B. Embeddings (`demo/embedding_demo.py`) | How the semantic and syntactic embeddings are made from text | ~20 s after models are downloaded |

### A. Analyses and figures on simulated neurons

The analysis demo uses the same functions as the real analyses, on a **simulated** dataset in
[`demo/data/demo_dataset.npz`](demo/data):

- 1,500 words with durations and word properties: part of speech and syntactic tree depth (driven by
  hidden "structure" factors), word frequency and a word vector (driven by hidden "meaning" factors)
- embeddings in the same roles as the real ones (64 dimensions): X (full), X̄ (syntactic) and
  X − X̄ (semantic), at a clean "compositional" level and a noisier "lexical" level
- 200 simulated neurons whose tuning is known: 30 tuned to meaning, 30 to structure, 50 to both,
  30 to the interaction of meaning and structure, and 60 untuned

> **The demo data are made up and are not a model of the recordings.** The words are rows of
> random numbers with no text, and the neurons are drawn from a random number generator. The
> tuning strengths, the proportions of each neuron type and the lower signal at the "lexical" level
> were chosen so the demo runs quickly and has a known answer, not fitted to the patient data. The
> demo's numbers (for example how many neurons encode each embedding) are therefore much larger than,
> and should not be compared with, those in the manuscript. The demo shows that the code runs,
> produces the figures and recovers known tuning. It is not evidence for the paper's results.

**Run it** from the repository root:

```
python3 demo/make_demo_data.py      # optional: regenerates demo/data/demo_dataset.npz (fixed seed)
python3 demo/run_demo.py            # analyses; saves results in the real analyses' file formats
python3 demo/make_demo_figures.py   # figures, made by the paper's own figure scripts
```

**What it runs.**

| Step | Code | Figure |
|---|---|---|
| Poisson ridge encoding with duration control, circular-shift null | `ConvoData/encoding/run_podcast_poisson_encoding.py` | encoding pies and Venn diagrams (`figures/make_podcast_encoding_figure_vennscale.py`) |
| Semantic × syntactic interaction test: main, interaction-only and full OLS models | `ConvoData/ridge_encoding_core.run_ols_three_models` | adjusted R² by model (`figures/make_adj_r2_swarm_podcast_semBox_tightzoom.py`), coefficient magnitudes (`figures/make_beta_magnitude_bars_dots.py`) |
| Mixed selectivity (PAIRS) on the full-model coefficients | `ConvoData/pairs_analysis.pairs_test` | `figures/make_pairs_summary_figure.py` |
| RSA vs number of neurons, shuffle null | `ConvoData/run_podcast_rsa.run_rsa` | `figures/make_podcast_rsa_4panel.py` |
| Purification check: decoding word properties from X and X̄ | `get_semantic_syntactic_embeddings/batch04_figure3_test_s1_fullX_and_Xbar_layer36.py` | same script |

**Expected output.** The printed output is in [`demo/expected_output.txt`](demo/expected_output.txt)
and the figures are in [`demo/expected_figures/`](demo/expected_figures). Your run writes
`demo/output/demo_summary.csv`, the results in `demo/output/results/` and the figures in
`demo/output/figures/`. Every demo figure is labelled "SIMULATED DATA". The figures use the same
layout as the manuscript figures, but their values come from the simulated data. In brief:

| Analysis | Expected result |
|---|---|
| Encoding | Meaning-tuned neurons are mostly found by the semantic embedding (compositional: 25 of 30) and structure-tuned neurons by the syntactic embedding (27 of 30), with more neurons at the compositional than the lexical level and overlap from the 50 mixed neurons |
| Interaction | Interactions are significant in all 30 interaction neurons at both levels, and the full model has higher adjusted R² than the main-effects model (paired t-test, p < 0.001) |
| PAIRS | Tuning angles cluster around balanced mixing (PAIRS p < 0.001) |
| RSA | Embedding–neural correlations are above the shuffle null and grow with the number of neurons |
| Purification | Part of speech and tree depth are decodable from both X and X̄; word frequency and word vectors only from X |

Untuned neurons pass the encoding test at about 9% (21 of 240 tests) rather than the nominal 5%,
because the demo uses only 40 circular shifts. Some neurons tuned to both meaning and structure also
show interactions in the OLS test (7–8 of 50), because firing rates are an exponential function of
the combined drive, which is itself multiplicative.

**Expected run time:** about 2.5 minutes on a standard CPU (measured: 155 s for the analyses and
7 s for the figures, Intel Xeon Gold 6348, no GPU, in a clean virtual environment). The demo uses
reduced settings (10 PCs, 40 circular shifts, fewer RSA repeats); the real analyses use the
defaults in each script.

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

### Choosing the regression model

Several encoding models are provided. All regress each neuron's response on the top principal
components (PCs) of one embedding (default 100 PCs) with ridge (L2) penalties, and all test
significance against nulls that shift or shuffle the neural data relative to the embedding.

| Option | Response | Model | Command |
|---|---|---|---|
| **Poisson, duration interaction ("durint")**, main model in the manuscript | spike counts from 80 ms after word onset to 80 ms after word offset | log μ = b0 + PC·b + c·dur + (PC × dur)·g | `encoding/run_podcast_poisson_encoding.py --variant durint --emb semantic:36` (add `--log_dur` for log duration) |
| Poisson, duration as a predictor | same counts | log μ = b0 + PC·b + c·dur | `--variant durpred` |
| Poisson, duration as an offset | same counts | log μ = b0 + PC·b + log(dur) | `--variant duroffset` |
| Poisson, fixed window, no duration term | counts 80–330 ms after onset | log μ = b0 + PC·b | `--variant fixed` |
| **Gaussian, duration interaction** | firing rates | rate = b0 + PC·b + c·log(dur) + (PC × log dur)·g | `encoding/run_gaussian_durint.py --dataset {podcast,convo,jabber} --emb syntax:0` |
| Gaussian, no duration control (original) | firing rates | rate = b0 + PC·b | `encoding/run_podcast_ridge_encoding.py`, `encoding/run_all_ridge_encoding.py`, `encoding/run_jabberwocky_ridge_encoding.py` |
| Conversation and Jabberwocky, Poisson | spike counts | durint, or fixed 250 / 500 ms windows | `encoding/run_convo_jabber_poisson.py --dataset {convo,jabber} --analysis {durint,fixed250,fixed500} --emb semantic:0` (`--cond {listen,self,other}` for conversation) |
| Semantic × syntactic interactions (OLS) | firing rates | main effects (top 3 semantic and 3 syntactic PCs), interactions only (their 9 products), or both | `interactions/run_podcast_encoding_interaction_ols.py --nPC_int 3` |

`--emb` takes `type:layer`, where type is `semantic` (X − X̄) or `syntax` (X̄), and the layer is 0
(lexical) or 36 (compositional) for GPT-2 large. Embedding file paths are set in each script
(`EMB_FILES` in `encoding/run_podcast_poisson_encoding.py`). The durint models are the recommended
default because firing over longer words is otherwise confounded with the embedding. The Poisson
version models the counts directly. The Gaussian version models firing rates and runs on a CPU. To use these models on new data from Python, call `run_podcast_poisson_encoding.evaluate`
or `ridge_encoding_core.run_ols_three_models` directly, as `demo/run_demo.py` does.

### Reproducing the results in the manuscript

Patient data are not public, so these steps need the original data files. Run from `ConvoData/`
(for example `python3 -u encoding/run_podcast_poisson_encoding.py ...`) unless noted. The job files in
`ConvoData/cluster_jobs/` hold the exact commands used on the cluster (submit from `ConvoData/`, for
example `sbatch cluster_jobs/run_convo_jabber_poisson.sbatch`).

| Result | Scripts (in order) | Figure script |
|---|---|---|
| Semantic and syntactic embeddings, podcast | `get_semantic_syntactic_embeddings/batch01_podcast_no_benepar.py`, then CSV conversion and X − X̄ (Section 1); all layers: `embeddings/embed_podcast_all_layers.py` | `6_figures/make_fig2A_decomposition.py` |
| Embedding validation (purification check) | `get_semantic_syntactic_embeddings/batch04_figure3_test_s1_fullX_and_Xbar_layer36.py`, `embeddings/purification_check_layers.py` | same scripts |
| Encoding proportions, podcast (lexical and compositional) | `encoding/run_podcast_poisson_encoding.py --variant durint --emb {semantic,syntax}:{0,36}` (`cluster_jobs/rerun_podcast_poisson_durint.sbatch`); Gaussian version: `encoding/run_gaussian_durint.py --dataset podcast --emb {semantic,syntax}:{0,36}` | `figures/make_encoding_figures_durint.py` |
| Encoding, conversation and Jabberwocky | `encoding/run_convo_jabber_poisson.py` (`cluster_jobs/run_convo_jabber_poisson.sbatch`) | `figures/make_encoding_figures_durint.py` |
| Semantic × syntactic interactions | `interactions/run_podcast_encoding_interaction_ols.py`, `interactions/run_podcast_interaction_ols_tvalues.py`, `interactions/beta_null_permtest_podcast.py`; conversation: `interactions/run_convo_encoding_interaction_ols.py` | `figures/make_adj_r2_swarm_podcast_semBox_tightzoom.py`, `figures/make_beta_magnitude_bars_dots.py`, `figures/make_sankey_m2_m3_tvalues.py` |
| RSA, podcast and Jabberwocky | `rsa/rsa_full_population_permtest.py` (full-population ρ and permutation p), `rsa/run_podcast_rsa.py`, `rsa/run_jabberwocky_rsa.py` (neuron decimation) | `figures/make_podcast_rsa_4panel.py`, `figures/make_jabberwocky_rsa_4panel.py` |
| RSA controls | `rsa/rsa_position_control.py`, `rsa/syntactic_rdm_explained.py`, `rsa/rsa_semantic_l0_repeat_paired_test.py` | `figures/plot_syntactic_rdm_explained.py` |
| MDS examples | `figures/make_podcast_mds_decimation.py --set 4`, `figures/make_gpt_sem_syn_mds.py` | same scripts |
| Layer robustness (layer 24, all layers) | `cluster_jobs/run_podcast_layer24_durint.sbatch`, `cluster_jobs/run_podcast_layers_durint.sbatch`, `rsa/run_podcast_rsa_layers.py --layers 24` | `figures/make_layer_sweep_figure.py` |
| Mixed selectivity (PAIRS) | `pairs/pairs_analysis.py`, `pairs/pairs_convo_analysis.py`, `pairs/pairs_jabberwocky_analysis.py` | `figures/make_pairs_summary_figure.py` |
| Words vs non-words | `word_nonword/reproduce_fig1d_franch.py`, `word_nonword/word_vs_nonword_duration_control.py`, `word_nonword/decode_word_vs_nonword_franch.py` | `figures/make_word_nonword_psth.py`, `figures/make_word_vs_nonword_figure.py` |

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
| `get_semantic_syntactic_embeddings/` | **Scripts used to get the semantic and syntactic embeddings** (podcast), run in order: `batch01_*.py` (parse, syntax-matched variants, GPT-2-large activations), `batch02_get_csv.ipynb` (to CSV), `batch03_get_emb.m` (semantic = X − X̄), then the check that the embeddings separate syntax from meaning: `batch04_figure3_test_s1_fullX_and_Xbar_layer36.{py,m}` (Caucheteux et al. 2021, Fig. 3) with `build_podcast_fasttext_vectors.py` (its word-vector target) |
| `ConvoData/` | All main analyses (Python), one folder per step. Run scripts from `ConvoData/` |
| `ConvoData/common/` | Shared code: `ridge_encoding_core.py` (ridge encoding, OLS three-model interaction test, CV R²), firing-rate loaders (`spike_rates.py`, `jabberwocky_spike_rates.py`), `venn_scale.py` |
| `ConvoData/embeddings/` | Embeddings for conversation and Jabberwocky, all-layer podcast embeddings, CSV conversion, purification check at any layer |
| `ConvoData/neural_data/` | Word windows, spike counts and firing rates |
| `ConvoData/encoding/` | Single-neuron encoding: Poisson and Gaussian ridge with and without duration control, cross-validated R² |
| `ConvoData/interactions/` | Semantic × syntactic interaction tests (OLS and ridge), t values, coefficient null tests |
| `ConvoData/rsa/` | Representational similarity analysis and its controls |
| `ConvoData/pairs/` | Mixed selectivity (PAIRS) |
| `ConvoData/word_nonword/` | Word vs non-word (Jabberwocky) responses and decoding |
| `ConvoData/figures/` | Figure scripts (`make_*.py`, `plot_*.py`); they read saved results |
| `ConvoData/cluster_jobs/` | SLURM (`.sbatch`) and shell job scripts used for the cluster runs |
| `ConvoData/convo_paths.py` | Puts the folders above on the Python import path, so scripts can import each other |
| `1_ANALYSES_encoding_ridge/`, `1_ANALYSES_RSA/` | Original MATLAB versions of encoding and RSA (superseded by the Python ports in `ConvoData/`) |
| `6_figures/` | Schematic and stimulus figure scripts |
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
| `get_semantic_syntactic_embeddings/batch01_semantic_syntax5_gpt2large.py`, `get_semantic_syntactic_embeddings/batch01_podcast_no_benepar.py` | Podcast |
| `ConvoData/embeddings/run_convo_semantic_syntax_embeddings.py` | Conversation transcripts (per patient) |
| `ConvoData/embeddings/run_jabberwocky_embeddings.py`, `embeddings/run_jabberwocky_fcfd_hybrid.py`, `embeddings/run_yfx_hybrid_embedding.py`, `embeddings/rerun_jabberwocky_corrected.py`, `embeddings/align_jabberwocky_podcast.py` | Jabberwocky (canonical stimulus, patient-specific hybrids, corrected tags) |
| `ConvoData/embeddings/embed_podcast_all_layers.py` | Podcast embeddings at every layer (0–36) for the layer sweep |
| `ConvoData/embeddings/postprocess_npy_to_csv.py`, `embeddings/postprocess_jabberwocky_npy_to_csv.py` | Convert to CSV, compute the semantic residual, drop punctuation |
| `ConvoData/embeddings/benepar_complexity_metrics.py` | Constituency-parse complexity metrics |

## 2. Neural data: firing rates and spike counts

Spikes from hippocampal single and multi-units are aligned to word onsets from the transcripts.

- **Rates** (spikes/s) in a word window starting 80 ms after onset, used by the Gaussian/OLS
  models and RSA.
- **Counts** for Poisson models, with fixed-window variants for duration controls.

| Script | Purpose |
|---|---|
| `ConvoData/neural_data/build_podcast_counts.py` | Podcast word-locked spike counts (528 units, 16 patients) |
| `ConvoData/neural_data/add_yfx_podcast_rates.py` | Podcast rates for one patient after correcting its transcript–spike clock offset |
| `ConvoData/neural_data/generate_listen_speak_windows.py`, `common/spike_rates.py` | Conversation windows (listening vs speaking) and rates |
| `ConvoData/neural_data/generate_jabberwocky_windows.py`, `common/jabberwocky_spike_rates.py`, `neural_data/build_jabberwocky_pooled_rates.py` | Jabberwocky windows, rates and pooled matrices |

## 3. Embedding validation (purification check)

Linear decoders test that the syntactic embedding keeps syntax but loses meaning. Part of speech
and syntactic tree depth should be decodable from both the original and the syntactic embedding.
Word frequency and fastText word vectors should be decodable from the original but much less from
the syntactic embedding.

- `get_semantic_syntactic_embeddings/batch04_figure3_test_s1_fullX_and_Xbar_layer36.py`: layer 36.
- `ConvoData/embeddings/purification_check_layers.py`: any layer.

## 4. Single-neuron encoding

For each neuron, firing is regressed on the top principal components of one embedding type
(lexical or compositional, semantic or syntactic). Significance is tested against null models.

| Script | Model |
|---|---|
| `ConvoData/encoding/run_podcast_poisson_encoding.py` | **Main model.** Poisson ridge on spike counts with a duration control (log word duration and PC × log-duration terms, "durint"). Penalized IRLS in PyTorch, cross-validated λ, shuffle and circular-shift nulls |
| `ConvoData/encoding/run_gaussian_durint.py` | Gaussian ridge with the same duration control |
| `ConvoData/encoding/run_convo_jabber_poisson.py` | Poisson durint for conversation (listening, speaking) and Jabberwocky |
| `ConvoData/encoding/run_podcast_poisson_matched.py`, `encoding/gaussian_ridge_null_comparison.py` | Model and null comparisons |
| `ConvoData/encoding/run_podcast_ridge_encoding.py`, `encoding/run_all_ridge_encoding.py`, `encoding/run_jabberwocky_ridge_encoding.py` | Original Gaussian ridge encoding (podcast, conversation, Jabberwocky) |
| `ConvoData/encoding/add_cv_r2_*.py` | Add cross-validated R² to saved results |

Layer robustness (layer 24 and the full 0–36 sweep) uses the same models through the
`cluster_jobs/run_podcast_layer*_durint.sbatch` jobs, plotted by `figures/make_layer_sweep_figure.py`.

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
| `ConvoData/common/ridge_encoding_core.py` (`run_ols_three_models`) | OLS three-model test |
| `ConvoData/interactions/run_podcast_encoding_interaction_ols.py`, `interactions/run_convo_encoding_interaction_ols.py` | Podcast and conversation runs |
| `ConvoData/interactions/run_podcast_interaction_ols_tvalues.py` | Coefficient t values and block partial F statistics for each neuron |
| `ConvoData/interactions/beta_null_permtest_podcast.py` | Null-corrected coefficient magnitudes |
| `ConvoData/interactions/run_*_encoding_interaction.py` | Ridge-regularized version of the same test |

## 6. Representational similarity analysis (RSA)

Representational dissimilarity matrices (cosine distance) are built for each embedding and for the
neural population (unit-normalized firing-rate vectors), then compared with Spearman correlation.

| Script | Purpose |
|---|---|
| `ConvoData/rsa/run_podcast_rsa.py`, `rsa/run_jabberwocky_rsa.py` | RSA versus number of neurons (decimation) with a shuffle null |
| `ConvoData/rsa/rsa_full_population_permtest.py` | Full-population permutation test |
| `ConvoData/rsa/run_podcast_rsa_layers.py` | RSA at any GPT-2 layer |
| `ConvoData/rsa/rsa_position_control.py`, `rsa/rsa_centering_check.py` | Control for word position in the sentence |
| `ConvoData/rsa/syntactic_rdm_explained.py`, `figures/plot_syntactic_rdm_explained.py` | What organizes each embedding RDM (position, part of speech, relation, word identity) |
| `ConvoData/rsa/rsa_semantic_l0_exclude_repeats.py`, `rsa/rsa_semantic_l0_repeat_paired_test.py` | Repeated-word control for the lexical semantic RSA |
| `ConvoData/rsa/rsa_wordlevel_check.py`, `rsa/rsa_compare_syntax_semantics.py` | Word-level scalar control; semantic vs syntactic RSA comparison |
| `ConvoData/rsa/rdm_reliability_correction.py`, `rsa/compare_rdm_scales.py` | RDM scale and reliability |
| `ConvoData/figures/make_podcast_mds_decimation.py`, `figures/make_gpt_sem_syn_mds.py`, `figures/make_podcast_mds_lexical.py` | Word-level MDS illustrations (embedding vs neural geometry) |

## 7. Mixed selectivity (PAIRS)

Tests whether neurons form separate semantic-only and syntax-only categories or one mixed
population, using the Projection Angle Index of Response Similarity (Raposo, Kaufman & Churchland,
2014).

- `ConvoData/pairs/pairs_analysis.py`: podcast.
- `ConvoData/pairs/pairs_convo_analysis.py`: conversation.
- `ConvoData/pairs/pairs_jabberwocky_analysis.py`: Jabberwocky.
- `ConvoData/pairs/pairs_decoding_analysis.py`, `pairs/pairs_decoding_multipc_analysis.py`: decoding-axis versions.

## 8. Words vs non-words

Compares hippocampal responses to real podcast words and Jabberwocky non-words in the patients who
heard both in the same session, following Franch et al. (2026).

| Script | Purpose |
|---|---|
| `ConvoData/word_nonword/reproduce_fig1d_franch.py`, `word_nonword/add_yfp_fig1d.py` | Reproduction of the published single-neuron result |
| `ConvoData/word_nonword/word_vs_nonword_duration_control.py`, `word_nonword/word_nonword_matched_test.py`, `word_nonword/word_nonword_glm_interaction.py`, `word_nonword/word_nonword_fixed_windows.py`, `word_nonword/word_vs_nonword_count_matched.py`, `word_nonword/word_nonword_relaxed_matching.py` | Duration, sample-size and window controls |
| `ConvoData/word_nonword/word_vs_nonword_no_function.py`, `word_nonword/word_nonword_function_control.py`, `word_nonword/word_nonword_vocab_nonwords.py` | Function-word and vocabulary controls |
| `ConvoData/word_nonword/word_vs_nonword_drift_null.py`, `word_nonword/word_nonword_rate_baseline.py` | Recording-drift nulls |
| `ConvoData/word_nonword/decode_word_vs_nonword*.py`, `word_nonword/decode_word_nonword_*.py`, `word_nonword/decode_final_content_vs_nonwords.py`, `word_nonword/decode_collab_methods.py` | Population decoding (linear SVM) |
| `ConvoData/word_nonword/single_neuron_word_vs_nonword.py`, `word_nonword/find_word_evoked_example_units.py`, `figures/make_word_nonword_psth.py` | Single-neuron tests and PSTHs |

## 9. Figures

Figure scripts are in `ConvoData/figures/` and named `make_*.py`. They read saved results and write PDF/PNG/SVG with editable
text (TrueType fonts) to a figures folder.

- **Encoding:** pie charts and Venn diagrams of encoding proportions (`make_*encoding_figure*.py`).
- **Interaction:** adjusted R² box plots (`make_adj_r2_swarm_podcast_semBox_tightzoom.py`, `make_adj_r2_swarm_convo_semBox_tightzoom.py`, `make_adj_r2_swarm_convo_semBox_row.py`), coefficient magnitudes
  (`make_beta_*.py`), neuron classification and Sankey diagrams (`figures/make_neuron_classification_bars.py`,
  `make_sankey_*.py`).
- **RSA:** scaling panels (`make_*_rsa_4panel.py`).
- **PSTHs:** `make_*_psth*.py`.
- **Schematics:** `6_figures/`.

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

Recording-session numbers are redacted in the published code: patient and session labels appear as
`PTYXX_task###`. Replace `###` with your own session identifiers (or edit the patient lists near
the top of each script) to run the conversation and Jabberwocky scripts on your data.

## Notebook outputs

Notebook outputs are stripped automatically at commit time by `tools/strip_ipynb_outputs.py`, so no
printed data reaches the repository. After cloning, enable the filter with:

```
git config filter.stripoutputs.clean "python3 tools/strip_ipynb_outputs.py"
git config filter.stripoutputs.smudge cat
```

## License

This code is released under the [Apache License 2.0](LICENSE).
