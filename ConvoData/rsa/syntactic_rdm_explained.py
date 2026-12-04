"""
What organizes each embedding RDM? Podcast tokens, cosine distance on GPT-2 embeddings (as the RSA).
(1) Pairs: rank-transformed distance regressed on pair predictors; R2 alone and unique (drop-one). 3 draws of 3,000 tokens.
(2) Tokens: share of total sum of squares (unit-norm vectors) between groups: POS, dependency relation, sentence position, word identity.
(3) Ward clustering of 1,500 tokens: cluster composition; NMI with POS / relation / position at k = 2..12. Saved for plotting.
Word text is used only to test identity and is never printed.
Usage: python3 -u rsa/syntactic_rdm_explained.py
"""
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from sklearn.metrics import normalized_mutual_info_score as nmi

R = "/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez"
OUT = os.path.join(R, "Jabberwocky", "SyntacticRDM")
os.makedirs(OUT, exist_ok=True)
FILES = {"lexical syntactic": "word_syntax_layer0.csv", "compositional syntactic": "word_syntax.csv",
         "lexical semantic": "word_semantic_layer0.csv", "compositional semantic": "word_semantic.csv"}
F = pd.read_csv(os.path.join(R, "features_noprunc.csv"))
n = len(F)
F["position"] = F.groupby("sentence_id").cumcount()
F["sent_len"] = F.groupby("sentence_id").position.transform("size")
F["pos_bin"] = np.minimum(F.position, 15)
word = pd.factorize(F.Word.astype(str).str.lower())[0]
ca = lambda c: pd.factorize(F[c])[0]
POS, REL, SENT = ca("pos"), ca("rel"), F.sentence_id.values


def pairs(idx):
    a, b = np.triu_indices(len(idx), 1)
    i, j = idx[a], idx[b]
    diff = lambda c: np.abs(F[c].values[i] - F[c].values[j]).astype(float)
    return {"same POS": (POS[i] == POS[j]) * 1., "same dependency relation": (REL[i] == REL[j]) * 1., "same word": (word[i] == word[j]) * 1.,
            "same sentence": (SENT[i] == SENT[j]) * 1., "position in sentence": diff("position"), "sentence length": diff("sent_len"), "tree depth": diff("tree_depth"),
            "node count": diff("orig_node_count"), "word frequency": diff("zipf_freq"), "distance in story": np.log1p(np.abs(i - j).astype(float))}, a, b


def r2(y, X):
    Z = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.solve(Z.T @ Z, Z.T @ y)
    return 1 - np.sum((y - Z @ b) ** 2) / np.sum((y - y.mean()) ** 2)


res = {}
E = {}
for name, fn in FILES.items():
    X = pd.read_csv(os.path.join(R, "npy_csv", fn)).values[:n].astype(np.float32)
    ok = np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0)
    E[name] = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9), ok)
    print(name, X.shape, "usable", int(ok.sum()), flush=True)
ok = np.all([v[1] for v in E.values()], 0)
print("usable in all", int(ok.sum()), flush=True)
idx0 = np.where(ok)[0]
rng = np.random.default_rng(1)
draws = [np.sort(rng.choice(idx0, 3000, replace=False)) for _ in range(3)]
rows = []
Ds = {}
for name, (U, _) in E.items():
    for s, idx in enumerate(draws):
        P, a, b = pairs(idx)
        d = 1 - np.sum(U[idx[a]] * U[idx[b]], 1)
        y = rankdata(d)
        Ds.setdefault(name, []).append(d)
        keys = list(P)
        full = r2(y, [P[k] for k in keys])
        for k in keys:
            rows.append(dict(rdm=name, draw=s, pred=k, alone=r2(y, [P[k]]), unique=full - r2(y, [P[q] for q in keys if q != k]), full=full, rho=spearmanr(y, P[k])[0] if s == 0 else np.nan))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "rdm_pair_predictors.csv"), index=False)
print("\nPAIRS: R2 alone / unique, %, mean of 3 draws; rank distance")
print((T.groupby(["pred", "rdm"]).alone.mean().unstack() * 100).round(2).to_string())
print((T.groupby(["pred", "rdm"]).unique.mean().unstack() * 100).round(2).to_string())
print("full model R2 %:", (T.groupby("rdm").full.mean() * 100).round(1).to_dict())
print("\nRDM correlations, Spearman (draw 0):")
names = list(E)
print(pd.DataFrame([[spearmanr(Ds[a][0], Ds[b][0])[0] for b in names] for a in names], index=names, columns=names).round(3).to_string())

print("\nTOKENS: share of total sum of squares between groups, % (chance by shuffling labels in parentheses)")
rows = []
for name, (U, _) in E.items():
    X = U[ok] - U[ok].mean(0)
    tot = np.sum(X ** 2)
    def eta(g):
        s = 0.
        for k in np.unique(g):
            m = g == k
            s += m.sum() * np.sum(X[m].mean(0) ** 2)
        return 100 * s / tot
    r = {"rdm": name}
    for lab, g in (("POS", POS[ok]), ("relation", REL[ok]), ("POS x relation", POS[ok] * 1000 + REL[ok]), ("position (0-15+)", F.pos_bin.values[ok]), ("word identity", word[ok])):
        r[lab] = eta(g); r[lab + " null"] = eta(rng.permutation(g))
    rows.append(r)
    c = np.linalg.svd(X[rng.choice(len(X), 3000, replace=False)], compute_uv=False) ** 2
    r["PC1-5"] = 100 * c[:5].sum() / c.sum(); r["PC to 50%"] = int(np.searchsorted(np.cumsum(c) / c.sum(), .5) + 1)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "rdm_token_variance.csv"), index=False)
print(pd.DataFrame(rows).set_index("rdm").round(1).T.to_string())

print("\nCLUSTERING: Ward on 1,500 tokens")
ci = np.sort(rng.choice(idx0, 1500, replace=False))
clu = {"idx": ci, "pos": F.pos.values[ci], "rel": F.rel.values[ci], "position": F.position.values[ci]}
for name, (U, _) in E.items():
    L = linkage(U[ci], "ward")
    clu[name] = dict(linkage=L, order=leaves_list(L), D=1 - U[ci] @ U[ci].T)
    print(f"\n{name}: NMI at k = 2,4,6,8,12")
    for lab, g in (("POS", clu["pos"]), ("relation", clu["rel"]), ("position 0-15+", np.minimum(clu["position"], 15))):
        print(f"  {lab:15s}", [round(nmi(g, fcluster(L, k, "maxclust")), 2) for k in (2, 4, 6, 8, 12)])
    if "syntactic" in name:
        for k in (2, 6):
            c = fcluster(L, k, "maxclust")
            print(f"  k={k}")
            for q in np.unique(c):
                m = c == q
                print(f"    cluster {q}: {int(m.sum())} tokens, POS {(pd.Series(clu['pos'][m]).value_counts(normalize=True).head(3).round(2)).to_dict()}, rel {(pd.Series(clu['rel'][m]).value_counts(normalize=True).head(3).round(2)).to_dict()}, median position {np.median(clu['position'][m]):.0f}")
pickle.dump(clu, open(os.path.join(OUT, "rdm_clustering.pkl"), "wb"))
