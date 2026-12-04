"""
PAIRS (Projection Angle Index of Response Similarity) analysis, port of the
method from Raposo, Kaufman & Churchland (2014) "A category-free neural
population supports evolving demands during decision-making", applied here
to test whether hippocampal neurons form discrete semantic-preferring /
syntax-preferring CATEGORIES, or a continuum of mixed tuning.

Feature space (analog of their 'feature-based' 2-decoder method): each
neuron's full-model standardized beta coefficients are summarized as
(||beta_semantic||, ||beta_syntax||) - the L2 norm of each predictor block's
coefficients - nonnegative "loadings" onto a semantic axis and a syntax axis.
Projected to a unit vector, only the ANGLE within the first quadrant
[0, pi/2] matters. If X, Y ~ iid N(0,1), (|X|,|Y|) has a uniform angle
distribution on [0, pi/2] by rotational symmetry of the 2D Gaussian - so a
principled random ("no clustering") null is: sample angles uniformly on
[0, pi/2].

Method:
  1. For each neuron, angle = atan2(||beta_syntax||, ||beta_semantic||) in [0, pi/2]
  2. For each neuron, find its k nearest neighbors by angular distance,
     average those k angular distances -> one near-neighbor angle per neuron
  3. theta_data = median of the near-neighbor-angle distribution
  4. Null: n_null datasets of n angles drawn uniform on [0, pi/2]; for each,
     compute the same near-neighbor-angle distribution and its median ->
     theta_random distribution (n_null values)
  5. k is auto-selected: smallest k such that median(theta_random) for that k
     exceeds a target angle (pi/8, matching the paper's feature-based-method
     target since we're in a 2D space)
  6. PAIRS statistic = 1 - theta_data / median(theta_random)
     (1 = perfect clustering, 0 = clustering matches chance)
  7. p-value: two-sided, comparing theta_data's position within the
     theta_random null distribution

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u pairs/pairs_analysis.py
"""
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

FIG_DIR = os.path.join("/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez", "6_figures")

PROJECT_ROOT = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
PODCAST_RES = os.path.join(PROJECT_ROOT, "PodcastEncodingInteractionResults")

TARGET_ANGLE = np.pi / 8
N_NULL = 2000
K_MAX = 300
SEED = 1


def median_knn_angle(angles, k):
    """angles: [n] array in [0, pi/2]. Returns median of each point's mean
    angular distance to its k nearest neighbors."""
    n = len(angles)
    diffs = np.abs(angles[:, None] - angles[None, :])
    np.fill_diagonal(diffs, np.inf)
    sorted_diffs = np.sort(diffs, axis=1)
    knn_mean = sorted_diffs[:, :k].mean(axis=1)
    return np.median(knn_mean)


def null_median_angle_for_k(n, k, n_null, rng):
    """For n points with uniform-random angles in [0, pi/2], the distribution
    (over n_null draws) of the median near-neighbor angle for a given k."""
    out = np.empty(n_null)
    for i in range(n_null):
        angles = rng.uniform(0, np.pi / 2, size=n)
        out[i] = median_knn_angle(angles, k)
    return out


def select_k(n, target_angle, n_null, rng):
    """Binary search: median(theta_random) is monotonically increasing in k,
    so find the smallest k for which it exceeds target_angle."""
    probe_n = min(n_null, 150)
    k_max = min(K_MAX, n - 1)

    def med_at(k):
        return np.median(null_median_angle_for_k(n, k, probe_n, rng))

    if med_at(k_max) <= target_angle:
        return k_max  # even the max k doesn't reach target; use it anyway

    lo, hi = 2, k_max
    while lo < hi:
        mid = (lo + hi) // 2
        if med_at(mid) > target_angle:
            hi = mid
        else:
            lo = mid + 1
    return lo


def pairs_test(features, target_angle=TARGET_ANGLE, n_null=N_NULL, seed=SEED, verbose=True, k=None):
    """
    features: [n_neurons x 2] array of nonnegative (semantic_loading, syntax_loading).
    Returns dict with k, theta_data, theta_random_median, pairs_stat, pval, null_dist.

    k: if given, use this fixed k directly (recommended when n is much larger
    than the original paper's neuron counts - their target-angle auto-selection
    doesn't converge to a genuinely "local" k at large n; a fixed k matching
    their reported feature-based-method range, k=9-24, keeps this a real
    nearest-neighbor test). If None, falls back to target-angle auto-selection.
    """
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    angles = np.arctan2(features[:, 1], features[:, 0])

    if k is None:
        k = select_k(n, target_angle, n_null, rng)
    theta_data = median_knn_angle(angles, k)
    null_dist = null_median_angle_for_k(n, k, n_null, rng)
    theta_random_median = np.median(null_dist)

    pairs_stat = 1 - theta_data / theta_random_median
    # two-sided p-value: how extreme is theta_data relative to the null distribution
    p_lower = np.mean(null_dist <= theta_data)
    p_upper = np.mean(null_dist >= theta_data)
    pval = 2 * min(p_lower, p_upper)
    pval = min(pval, 1.0)

    if verbose:
        print(f"  n_neurons={n}  k={k}  theta_data={theta_data:.4f} rad ({np.degrees(theta_data):.2f} deg)")
        print(f"  theta_random median={theta_random_median:.4f} rad ({np.degrees(theta_random_median):.2f} deg)")
        print(f"  PAIRS = {pairs_stat:.4f}   p = {pval:.4f}")

    return {"k": k, "theta_data": theta_data, "theta_random_median": theta_random_median,
            "pairs_stat": pairs_stat, "pval": pval, "null_dist": null_dist, "angles": angles}


def plot_angle_distribution(angles, null_dist_angles, layer, k, pairs_stat, pval):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(0, np.pi / 2, 25)
    ax.hist(np.degrees(angles), bins=np.degrees(bins), color="#7B5FC4", alpha=0.75,
            density=True, label="observed neurons")
    ax.hist(np.degrees(null_dist_angles), bins=np.degrees(bins), color="0.6", alpha=0.4,
            density=True, label="uniform null (example draw)", zorder=0)
    ax.set_xlabel("angle (deg): 0=pure semantic, 90=pure syntax")
    ax.set_ylabel("density")
    ax.set_title(f"Podcast layer {layer}: neuron tuning angle distribution\n"
                 f"PAIRS={pairs_stat:.3f}, p={pval:.4f}, k={k}", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(os.path.join(FIG_DIR, f"pairs_angle_dist_layer{layer}.{ext}"), **kw)
    plt.close(fig)
    print(f"Saved pairs_angle_dist_layer{layer}.{{png,pdf,svg}}")


def main():
    for layer in (0, 36):
        with open(os.path.join(PODCAST_RES, f"three_models_ols_layer{layer}_nPC3.pkl"), "rb") as f:
            r = pickle.load(f)
        Beta = r["full"]["Beta"]
        g = r["full_predictor_groups"]
        sem_loading = np.linalg.norm(Beta[g["word"][0]:g["word"][1]], axis=0)
        syn_loading = np.linalg.norm(Beta[g["context"][0]:g["context"][1]], axis=0)
        features = np.stack([sem_loading, syn_loading], axis=1)

        print(f"\n=== Podcast layer {layer}: PAIRS test (semantic vs syntax loading) ===")
        k = 24
        res = pairs_test(features, k=k)
        rng = np.random.default_rng(SEED + 1)
        null_example_angles = rng.uniform(0, np.pi / 2, size=len(res["angles"]))
        plot_angle_distribution(res["angles"], null_example_angles, layer, k,
                                 res["pairs_stat"], res["pval"])


if __name__ == "__main__":
    main()
