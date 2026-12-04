"""Adds cv_r2 (add_cv_r2_gaussian_durint.cv_r2) to the podcast Gaussian durint results for the given layers."""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convo_paths  # noqa: F401,E402  (puts every ConvoData code folder on the import path)
import os, sys, pickle
import run_gaussian_durint as GD, add_cv_r2_gaussian_durint as A
for L in map(int, sys.argv[1:]):
    for t in ("semantic", "syntax"):
        path = os.path.join(GD.OUT_ROOT, f"gaussian_durint_podcast_listen_{t}_layer{L}.pkl")
        res = pickle.load(open(path, "rb"))
        for pid, X, Y, dur, _ in GD.podcast_sets((t, L)):
            if pid in res["patients"]:
                res["patients"][pid]["cv_r2"] = A.cv_r2(X, Y, dur)
        pickle.dump(res, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
        print(f"cv_r2 added: {t} L{L} ({GD.DEV})", flush=True)
