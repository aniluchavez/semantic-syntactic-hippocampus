"""
Gaussian ridge encoding (ridge_encoding_core: 100 PCs, 5-fold CV, per-neuron lambda) on the podcast
528-neuron rates, tested against two nulls from the same fit: random word shuffles (as in the main analysis)
and circular shifts >= 100 words (Franch et al.; preserves slow drifts). Saves per-neuron results.
Output: PodcastEncodingResults/null_comparison/gaussian_ridge_nulls_{type}_layer{L}.pkl + summary.csv
Usage: python3 -u encoding/gaussian_ridge_null_comparison.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import sys,numpy as np,pandas as pd,pickle
sys.path.insert(0,"/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/ConvoData")
import ridge_encoding_core as rec, run_podcast_ridge_encoding as P
from sklearn.model_selection import KFold
rates=P.load_rates(); lam=np.logspace(-3,5,15); rng=np.random.default_rng(0); NN=100
OUT='/scratch/aniluchavez/semantic_syntactic_emb_project_for_Chavez/PodcastEncodingResults/null_comparison'
rows=[]
for emb in (("semantic",36),("syntax",36),("semantic",0),("syntax",0)):
    X,Y=P.load_aligned(*emb,rates); n=len(X)
    Xz=(X-X.mean(0))/(X.std(0)+1e-12); sc,_=rec.pca_svd_no_center(Xz); Xp=np.c_[np.ones(n),sc[:,:100]]
    fd=rec.build_ridge_ops(Xp,list(KFold(5,shuffle=True,random_state=1).split(Xp)),lam)
    obs=rec.cv_loglik_all(Y,fd,len(lam)).max(0)
    res={}; save={"embedding_type":emb[0],"layer":emb[1],"n_null":NN,"obsStat":obs}
    for name,fn in (("random shuffle",lambda: Y[rng.permutation(n)]),("circular shift",lambda: np.roll(Y,int(rng.integers(100,n-100)),0))):
        null=np.array([rec.cv_loglik_all(fn(),fd,len(lam)).max(0) for _ in range(NN)])
        p=(1+(null>=obs).sum(0))/(1+NN); res[name]=100*np.mean(p<0.05)
        k=name.split()[0]; save[f"nullStat_{k}"]=null; save[f"pval_{k}"]=p; save[f"is_sig_{k}"]=p<0.05
    pickle.dump(save,open(f"{OUT}/gaussian_ridge_nulls_{emb[0]}_layer{emb[1]}.pkl","wb"))
    rows.append({"embedding":emb[0],"layer":emb[1],"pct_sig_shuffle":res["random shuffle"],"pct_sig_circular_shift":res["circular shift"],"n_neurons":Y.shape[1],"n_null":NN})
    pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv",index=False)
    print(f"{emb[0]:8s} L{emb[1]:<2d}: % significant  random-shuffle null {res['random shuffle']:.1f}%  |  circular-shift null {res['circular shift']:.1f}%  (528 neurons, {NN} nulls)",flush=True)
