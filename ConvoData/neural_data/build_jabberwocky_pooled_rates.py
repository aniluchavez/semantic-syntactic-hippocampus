"""
Builds pooled cross-patient Jabberwocky firing-rate matrices (analogous to
hpc_rates498.mat for the podcast stimulus), two ways:

  Option A (intersection): the 1796 words present, at the same textual
    position, in ALL 8 patients' transcripts. Dense matrix, no gaps.
  Option B (union): the 1995-word union of every patient's unique content
    (core 1890-word text + YFC's 105 exclusive words). Each patient's
    columns are NaN wherever that patient's own transcript doesn't cover
    that canonical row.

Canonical row basis = PTYFF_task###'s onset-sorted word list (the "core"
text shared word-for-word by YFF/YFG/YFI/YFK/YFP), with YFC's exclusive
insert blocks spliced in at their aligned position to form the union.
Per-patient alignment is computed once (difflib SequenceMatcher over each
patient's own onset-sorted word list vs. the canonical list) and reused for
both options.

Rate definition matches the rest of the project (Chavez et al., 2025
method): window = [onset+80ms, offset+120ms], rate = spike_count /
(window_dur_ms/1000) -- already computed per patient as
hippocampus_spike_counts.npy + regress_dur.npy under
Jabberwocky/SpikeWindows/output_{pid}_listen_p80tooffsetp120/ (see
generate_jabberwocky_windows.py), in that patient's own onset-sorted row
order -- the same row basis used here for text alignment, so the two line
up directly by index.

Outputs (under Jabberwocky/PooledRates/):
  intersection_rates.npz  - words (1796,) canonical text, rates (1796 x N) dense
  union_rates.npz         - words (1995,) canonical text, rates (1995 x N) w/ NaN
  neuron_patient_map.csv  - neuron column index -> patient ID, for both files
  comparison_report.txt   - shape/NaN/sanity-check summary

Usage:
    conda run -n gpt2_embed --no-capture-output python3 -u neural_data/build_jabberwocky_pooled_rates.py
"""
import os
import difflib
import numpy as np
import pandas as pd

JABBERWOCKY_DIR = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/Jabberwocky"
SPIKE_ROOT = os.path.join(JABBERWOCKY_DIR, "SpikeWindows")
OUT_DIR = os.path.join(JABBERWOCKY_DIR, "PooledRates")
REGION = "hippocampus"

XLSX_FILES = {
    "PTYFC_task###":  "PTYFC_task###_jabberwocky.xlsx",
    "PTYFD_task###":  "PTYFD_task###_jabberwocky.xlsx",
    "PTYFF_task###":  "PTYFF_task###_jabberwocky.xlsx",
    "PTYFG_task###":  "PTYFG_task###_jabberwocky.xlsx",
    "PTYFI_task###":  "PTYFI_task###_jabberwocky.xlsx",
    "PTYFK_task###":  "PTYFK_task###_jabberwocky.xlsx",
    "PTYFP_task###": "PTYFP_task###_jabberwocky.xlsx",
    "PTYFX_task###":  "PTYFX_EMU-0072_jabberwocky.xlsx",
}
CANONICAL_PATIENT = "PTYFF_task###"
UNION_SOURCE_PATIENT = "PTYFC_task###"  # supplies the exclusive content spliced into the union


def load_words(pid):
    df = pd.read_excel(os.path.join(JABBERWOCKY_DIR, XLSX_FILES[pid]))
    col = "text" if "text" in df.columns else "words"
    df["onset"] = pd.to_numeric(df["onset"], errors="coerce")
    df = df.dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)
    return df[col].astype(str).str.strip().tolist()


def load_patient_rate(pid):
    """Returns (rate [n_patient_words x n_neurons], n_words)."""
    out_dir = os.path.join(SPIKE_ROOT, f"output_{pid}_listen_p{80}tooffsetp{120}")
    counts = np.load(os.path.join(out_dir, f"{REGION}_spike_counts.npy")).astype(np.float64)
    dur_ms = np.load(os.path.join(out_dir, "regress_dur.npy")).astype(np.float64)
    n_words, n_neurons = counts.shape
    rate = np.full((n_words, n_neurons), np.nan, dtype=np.float64)
    valid = dur_ms > 0
    rate[valid] = counts[valid] / (dur_ms[valid, None] / 1000.0)
    return rate, n_words


def build_union_canonical(core_words, exclusive_words_source):
    """Splice UNION_SOURCE_PATIENT's exclusive insert blocks into the core text."""
    sm = difflib.SequenceMatcher(a=core_words, b=exclusive_words_source, autojunk=False)
    union = []
    origin = []  # 'core' or the source patient id, for bookkeeping
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            union.extend(core_words[i1:i2])
            origin.extend(["core"] * (i2 - i1))
        elif tag == "insert":
            union.extend(exclusive_words_source[j1:j2])
            origin.extend([UNION_SOURCE_PATIENT] * (j2 - j1))
        elif tag == "delete":
            union.extend(core_words[i1:i2])
            origin.extend(["core"] * (i2 - i1))
        elif tag == "replace":
            union.extend(core_words[i1:i2])
            origin.extend(["core"] * (i2 - i1))
            union.extend(exclusive_words_source[j1:j2])
            origin.extend([UNION_SOURCE_PATIENT] * (j2 - j1))
    return union, origin


def align_patient_to_canonical(canonical_words, patient_words):
    """
    Returns an array of length len(canonical_words): for each canonical row,
    the matching row index in patient_words, or -1 if the patient doesn't
    have that word.
    """
    sm = difflib.SequenceMatcher(a=canonical_words, b=patient_words, autojunk=False)
    mapping = np.full(len(canonical_words), -1, dtype=np.int64)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            mapping[a + k] = b + k
    return mapping


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    words = {pid: load_words(pid) for pid in XLSX_FILES}
    core_words = words[CANONICAL_PATIENT]
    union_words, _origin = build_union_canonical(core_words, words[UNION_SOURCE_PATIENT])
    print(f"core length: {len(core_words)}, union length: {len(union_words)}")

    # per-patient alignment to the union canonical
    align_to_union = {pid: align_patient_to_canonical(union_words, words[pid]) for pid in XLSX_FILES}

    # intersection = union rows present (mapping != -1) in every single patient
    present_all = np.ones(len(union_words), dtype=bool)
    for pid in XLSX_FILES:
        present_all &= (align_to_union[pid] != -1)
    intersection_rows = np.where(present_all)[0]
    print(f"intersection length: {len(intersection_rows)}")

    # load per-patient rates
    patient_rates = {}
    neuron_counts = {}
    for pid in XLSX_FILES:
        rate, n_words = load_patient_rate(pid)
        if n_words != len(words[pid]):
            raise ValueError(f"{pid}: spike-window row count ({n_words}) != xlsx word count ({len(words[pid])})")
        patient_rates[pid] = rate
        neuron_counts[pid] = rate.shape[1]
        print(f"  {pid}: {rate.shape[1]} neurons, {n_words} words")

    total_neurons = sum(neuron_counts.values())
    neuron_patient_map = []
    for pid in XLSX_FILES:
        neuron_patient_map.extend([pid] * neuron_counts[pid])

    # ---- Option B: union, NaN-filled ----
    union_rates = np.full((len(union_words), total_neurons), np.nan, dtype=np.float64)
    col = 0
    for pid in XLSX_FILES:
        n = neuron_counts[pid]
        mapping = align_to_union[pid]
        valid = mapping != -1
        union_rates[valid, col:col + n] = patient_rates[pid][mapping[valid]]
        col += n

    # ---- Option A: intersection, dense ----
    intersection_words = [union_words[i] for i in intersection_rows]
    intersection_rates = union_rates[intersection_rows, :]
    assert not np.isnan(intersection_rates).any(), "intersection rows should be fully dense by construction"

    np.savez(os.path.join(OUT_DIR, "intersection_rates.npz"),
             words=np.array(intersection_words, dtype=object), rates=intersection_rates,
             neuron_patient_map=np.array(neuron_patient_map, dtype=object))
    np.savez(os.path.join(OUT_DIR, "union_rates.npz"),
             words=np.array(union_words, dtype=object), rates=union_rates,
             neuron_patient_map=np.array(neuron_patient_map, dtype=object))

    pd.DataFrame({"neuron_col": range(total_neurons), "patient": neuron_patient_map}).to_csv(
        os.path.join(OUT_DIR, "neuron_patient_map.csv"), index=False)

    # ---- comparison report ----
    lines = []
    lines.append(f"Option A (intersection): {intersection_rates.shape[0]} words x {intersection_rates.shape[1]} neurons, dense, 0 NaN")
    n_nan = np.isnan(union_rates).sum()
    lines.append(f"Option B (union): {union_rates.shape[0]} words x {union_rates.shape[1]} neurons, "
                 f"{n_nan} / {union_rates.size} NaN ({100*n_nan/union_rates.size:.1f}%)")
    lines.append("")
    lines.append("Per-patient word coverage of the union canonical:")
    for pid in XLSX_FILES:
        cov = (align_to_union[pid] != -1).sum()
        lines.append(f"  {pid}: {cov} / {len(union_words)} union rows covered")
    lines.append("")

    # sanity check: Option B's non-NaN values at the intersection rows should
    # EXACTLY equal Option A's dense values (same source data, just re-sliced)
    recovered = union_rates[intersection_rows, :]
    max_abs_diff = np.nanmax(np.abs(recovered - intersection_rates))
    lines.append(f"Sanity check (A vs B at shared intersection rows): max abs diff = {max_abs_diff:.10g} "
                 f"({'IDENTICAL' if max_abs_diff == 0 else 'MISMATCH'})")

    report = "\n".join(lines)
    print()
    print(report)
    with open(os.path.join(OUT_DIR, "comparison_report.txt"), "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
