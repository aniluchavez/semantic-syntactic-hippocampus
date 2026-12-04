"""
Primary test (chosen up front): 6 patients, 208 neurons, quasi-Poisson GLM, podcast content words vs Jabberwocky content rows.
  main        : count ~ log(dur) + word                        (DC.run_glm)
  interaction : count ~ log(dur) + stim + type + stim x type   vs the same model without stim x type
                stim = podcast / Jabberwocky; type = content / function.
                Coefficient > 0: podcast-over-Jabberwocky log rate ratio is larger for content rows than for function rows.
Across neurons: signed-rank on the interaction coefficient (neurons with spikes in all four cells) and on the
adjusted sp/s difference of differences at the patient's median duration.
Sensitivity: (a) adding log(dur) x stim and log(dur) x type; (b) Jabberwocky content rows restricted to tokens that are not
real English (not in the podcast vocabulary, wordfreq Zipf < 2). No word text is printed.
Usage: python3 -u word_nonword/word_nonword_glm_interaction.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, false_discovery_control
from wordfreq import zipf_frequency
import word_vs_nonword_duration_control as DC
from decode_word_vs_nonword_franch import KEEP

PTS = ["YFD", "YFF", "YFG", "YFI", "YFK", "YFX"]
CONTENT = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"]
FIG = os.path.join(DC.R, "6_figures")
norm = lambda s: re.sub(r"[^a-z']", "", str(s).lower())


def good(R, dur):
    return np.isfinite(R).all(1) & np.isfinite(dur) & (dur > 0)


def fit_interaction(data, content, jab_content=None, dur_terms=False):
    rows = []
    for pt in PTS:
        d = data[pt]
        jc = d["jc"] if jab_content is None else jab_content(d)
        gw, gn = good(d["W"], d["dW"]), good(d["N"], d["dN"])
        i_wc, i_wf = np.where(gw & content)[0], np.where(gw & ~content)[0]
        i_nc, i_nf = np.where(gn & jc)[0], np.where(gn & ~d["jc"])[0]
        dur = np.r_[d["dW"][i_wc], d["dW"][i_wf], d["dN"][i_nc], d["dN"][i_nf]]
        ld = np.log(dur) - np.mean(np.log(dur))
        stim = np.r_[np.ones(len(i_wc) + len(i_wf)), np.zeros(len(i_nc) + len(i_nf))]
        typ = np.r_[np.ones(len(i_wc)), np.zeros(len(i_wf)), np.ones(len(i_nc)), np.zeros(len(i_nf))]
        base = [np.ones(len(dur)), ld, stim, typ] + ([ld * stim, ld * typ] if dur_terms else [])
        X0 = np.column_stack(base)
        X1 = np.column_stack(base + [stim * typ])
        md = np.median(dur)
        x = np.log(md) - np.mean(np.log(dur))
        for u in range(d["W"].shape[1]):
            cells = (d["W"][i_wc, u], d["W"][i_wf, u], d["N"][i_nc, u], d["N"][i_nf, u])
            y = np.round(np.r_[cells[0], cells[1], cells[2], cells[3]] * dur / 1000.0)
            sp = np.split(y, np.cumsum([len(c) for c in cells])[:-1])
            r = dict(patient=pt, unit=u, n_wc=len(i_wc), n_wf=len(i_wf), n_nc=len(i_nc), n_nf=len(i_nf), all_cells=all(s.sum() > 0 for s in sp),
                     p_int=1.0, beta_int=np.nan, dd=np.nan, eff_content=np.nan, eff_function=np.nan, beta_stim_fn=np.nan)
            if y.sum() >= 5:
                try:
                    p, m, _ = DC.nested_f(y, X0, X1)
                    b = dict(zip(range(X1.shape[1]), m.params))
                    k = X1.shape[1] - 1
                    # adjusted rate per cell at the median duration
                    def rate(s, t):
                        eta = b[0] + b[1] * x + b[2] * s + b[3] * t + b[k] * s * t
                        if dur_terms:
                            eta += b[4] * x * s + b[5] * x * t
                        return np.exp(eta) / md * 1000
                    ec, ef = rate(1, 1) - rate(0, 1), rate(1, 0) - rate(0, 0)
                    r.update(p_int=p, beta_int=b[k], eff_content=ec, eff_function=ef, dd=ec - ef, beta_stim_fn=b[2])
                except Exception:
                    pass
            rows.append(r)
    df = pd.DataFrame(rows)
    df["q_int"] = false_discovery_control(df.p_int.fillna(1).values, method="bh")
    return df


def rep_main(lab, g):
    ok = g.dropna(subset=["rate_word", "rate_nonword"])
    s = ok[ok.q < .05]
    up, dn = int((s.beta > 0).sum()), int((s.beta < 0).sum())
    print(f"{lab}: differ {len(s)}/{len(ok)}, words/non {up}/{dn} (binom P {binomtest(up, up + dn).pvalue:.3g}), selected {s.rate_word.mean():.2f} vs {s.rate_nonword.mean():.2f}, "
          f"P {wilcoxon(s.rate_word, s.rate_nonword).pvalue:.3g} | all {ok.rate_word.mean():.2f} vs {ok.rate_nonword.mean():.2f}, "
          f"P {wilcoxon(ok.rate_word, ok.rate_nonword).pvalue:.3g}, words higher {int((ok.beta > 0).sum())}/{len(ok)}")


def rep_int(lab, x):
    o = x[x.all_cells & x.beta_int.notna()]
    s = x[x.q_int < .05]
    a = x.dropna(subset=["dd"])
    print(f"{lab}: interaction sig FDR {len(s)}/{len(x)} (content>function {int((s.beta_int > 0).sum())}, function>content {int((s.beta_int < 0).sum())}), uncorrected {int((x.p_int < .05).sum())} | "
          f"coef n={len(o)}, median {o.beta_int.median():+.3f}, positive {int((o.beta_int > 0).sum())}/{len(o)}, signed-rank P {wilcoxon(o.beta_int).pvalue:.3g} | "
          f"sp/s n={len(a)}: content effect {a.eff_content.mean():+.3f}, function effect {a.eff_function.mean():+.3f}, difference {a.dd.mean():+.3f}, signed-rank P {wilcoxon(a.dd).pvalue:.3g}")


def main():
    F = pd.read_csv(os.path.join(DC.R, "features_noprunc.csv"))
    content = F.pos.isin(CONTENT).values
    data = DC.load()
    X = pd.read_excel(os.path.join(DC.R, "Jabberwocky", "PTYFF_task###_jabberwocky.xlsx"))
    X["onset"] = pd.to_numeric(X.onset, errors="coerce")
    X = X.dropna(subset=["onset"]).sort_values("onset")
    txt = [norm(t) for t in X[[c for c in X.columns if c in ("text", "words")][0]]]
    vocab = {norm(w) for w in F.Word}
    real = np.array([(t in vocab) or zipf_frequency(t, "en") >= 2.0 for t in txt])
    assert len(real) == 1890
    def strict(d):
        r = real if len(d["N"]) == 1890 else real[KEEP]
        return d["jc"] & ~r
    print("rows per patient (podcast content/function, Jabberwocky content/strict non-word/function):")
    for pt in PTS:
        d = data[pt]
        print(f"  {pt}: {int(content.sum())}/{int((~content).sum())}, {int(d['jc'].sum())}/{int(strict(d).sum())}/{int((~d['jc']).sum())}; median dur ms {np.nanmedian(d['dW'][content]):.0f}/{np.nanmedian(d['dW'][~content]):.0f}, {np.nanmedian(d['dN'][d['jc']]):.0f}/{np.nanmedian(d['dN'][~d['jc']]):.0f}")

    print("\nMAIN: content words vs Jabberwocky content rows")
    g = DC.run_glm(data, PTS, content, "content")
    g.to_csv(os.path.join(DC.OUT, "glm_primary_content_vs_jabcontent_6patients.csv"), index=False)
    rep_main("6 patients", g)
    for pt in PTS:
        o = g[g.patient == pt].dropna(subset=["rate_word", "rate_nonword"]); s = o[o.q < .05]
        print(f"  {pt}: differ {len(s)}/{len(o)}, words/non {int((s.beta > 0).sum())}/{int((s.beta < 0).sum())}; all {o.rate_word.mean():.2f} vs {o.rate_nonword.mean():.2f}, higher {int((o.beta > 0).sum())}/{len(o)}, P {wilcoxon(o.rate_word, o.rate_nonword).pvalue:.3g}")
    ok = g.dropna(subset=["rate_word", "rate_nonword"])
    DC.plot(ok[ok.q < .05], os.path.join(FIG, "fig1d_glm_primary_content_6patients_FDR"))

    print("\nSENSITIVITY: Jabberwocky rows restricted to not-real-English tokens")
    d2 = {p: {**data[p], "jc": strict(data[p])} for p in PTS}
    rep_main("6 patients", DC.run_glm(d2, PTS, content, "content"))

    print("\nINTERACTION: stim x type")
    x = fit_interaction(data, content)
    x.to_csv(os.path.join(DC.OUT, "glm_interaction_stim_by_type_6patients.csv"), index=False)
    rep_int("6 patients", x)
    for pt in PTS:
        rep_int(f"  {pt}", x[x.patient == pt])
    print("\nSENSITIVITY, interaction:")
    rep_int("+ dur x stim, dur x type", fit_interaction(data, content, dur_terms=True))
    rep_int("not-real-English content rows", fit_interaction(data, content, jab_content=strict))


if __name__ == "__main__":
    main()
