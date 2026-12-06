"""Sensitivity and confound analyses requested after the mock review (added after the pre-specified plan; reported as such).

All analyses use the subject-wise 10-fold split of the primary partition unless stated, seed 42 unless stated.
  replay      primary setting again, with per-window predictions saved (position analysis, reproducibility check)
  bandpass    1-40 Hz zero-phase FIR band-pass on each recording before windowing
  posterior   occipital and parieto-occipital channels only (O*, PO*, Iz)
  frontal     frontal channels only (Fp*, AF*, F* without FC/FT); these carry most blink and eye-movement activity
  win2, win4  non-overlapping windows of 2 s and 4 s
  timeblock   window-level split in contiguous time blocks: fold k tests the k-th fifth of every recording
  riemann     covariance (OAS) + tangent space + logistic regression, primary split and random window split, 3 seeds

Usage: python sensitivity.py DATA_DIR OUT_DIR ANALYSIS [--seeds 42] [--models ...]
"""
import argparse, json, os, sys, time
import numpy as np
import mne
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiment as RE

ANALYSES = ["replay", "bandpass", "posterior", "frontal", "win2", "win4", "timeblock", "riemann"]


def pick(chans, kind):
    up = [c.upper() for c in chans]
    if kind == "posterior":
        return [i for i, c in enumerate(up) if c.startswith("O") or c.startswith("PO") or c == "IZ"]
    if kind == "frontal":
        return [i for i, c in enumerate(up) if c.startswith("FP") or c.startswith("AF") or (c.startswith("F") and not c.startswith(("FC", "FT")))]


def bandpass(subj):
    out = {}
    for s, runs in subj.items():
        out[s] = {lab: mne.filter.filter_data(sig.astype(np.float64), RE.FS, 1.0, 40.0, verbose="ERROR").astype(np.float32) for lab, sig in runs.items()}
    return out


def riemann_fit_predict(Xtr, ytr, Xte):
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    m = make_pipeline(Covariances("oas"), TangentSpace(metric="riemann"), LogisticRegression(max_iter=2000))
    return m.fit(Xtr, ytr).predict(Xte)


def score(y, pred, g, names, folds_info):
    return {"macro-F1": f1_score(y, pred, average="macro"), "balanced accuracy": balanced_accuracy_score(y, pred),
            "MCC": matthews_corrcoef(y, pred), "confusion": confusion_matrix(y, pred).tolist(), "folds": folds_info,
            "per_subject_macroF1": {names[s]: f1_score(y[g == s], pred[g == s], average="macro") for s in np.unique(g)}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("analysis", choices=ANALYSES)
    ap.add_argument("--seeds", nargs="*", type=int, default=None); ap.add_argument("--models", nargs="*", default=RE.MODELS)
    ap.add_argument("--subjects", type=int, default=109)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    seeds = a.seeds or ([42, 52, 62] if a.analysis == "riemann" else [42])
    subj, excluded, chans = RE.load(a.data, a.subjects); names = sorted(subj)
    if a.analysis == "bandpass": subj = bandpass(subj)
    if a.analysis in ("posterior", "frontal"):
        idx = pick(chans, a.analysis); subj = {s: {l: x[idx] for l, x in r.items()} for s, r in subj.items()}
        used = [chans[i] for i in idx]
    else:
        used = chans
    if a.analysis in ("win2", "win4"):
        RE.WIN = RE.FS * (2 if a.analysis == "win2" else 4)
    X, y, g, pos = RE.windows(subj, RE.WIN)
    path = os.path.join(a.out, "sens_%s.json" % a.analysis)
    res = json.load(open(path)) if os.path.exists(path) else {"analysis": a.analysis, "window": RE.WIN, "channels": used,
           "n_windows": int(len(y)), "n_subjects": len(names), "excluded": excluded, "runs": {}}
    print(a.analysis, "subjects", len(names), "windows", len(y), "channels", len(used), flush=True)
    splits = {"subject-wise": "group"} if a.analysis != "riemann" else {"subject-wise": "group", "random window": "random"}
    if a.analysis == "timeblock": splits = {"time-block": "block"}
    models = ["Riemann TS + LR"] if a.analysis == "riemann" else a.models
    F = None if a.analysis == "riemann" else RE.bandpower(X)
    for split, kind in splits.items():
        for seed in seeds:
            if kind == "group":
                perm = np.random.RandomState(seed).permutation(len(names)); folds = list(GroupKFold(min(RE.K, len(names))).split(X, y, perm[g]))
            elif kind == "random":
                folds = list(KFold(RE.K, shuffle=True, random_state=seed).split(X, y))
            else:   # contiguous fifths of each recording; every subject appears in training and test
                n_per = {}
                for gi, lab, p in zip(g, y, pos): n_per[(gi, lab)] = max(n_per.get((gi, lab), 0), p + RE.WIN)
                blk = np.array([min(4, int(5 * p / n_per[(gi, lab)])) for gi, lab, p in zip(g, y, pos)])
                folds = [(np.where(blk != k)[0], np.where(blk == k)[0]) for k in range(5)]
            for mname in models:
                key = "%s|%s|%d" % (split, mname, seed)
                if key in res["runs"]: continue
                pred = np.full(len(y), -1); finfo = []
                for fi, (tr, te) in enumerate(folds):
                    if mname == "Riemann TS + LR":
                        p = riemann_fit_predict(X[tr].astype(np.float64), y[tr], X[te].astype(np.float64)); info = {}
                    elif mname in ("1D-CNN-BiLSTM", "EEGNet"):
                        p, ep = RE.train_deep(RE.CNNBiLSTM if mname == "1D-CNN-BiLSTM" else RE.EEGNet, X[tr], y[tr], g[tr], X[te], seed * 100 + fi, kind == "group"); info = {"epochs": ep}
                    else:
                        p, info = RE.classical(mname, F[tr], y[tr], g[tr], F[te], seed * 100 + fi, kind == "group")
                    pred[te] = p
                    finfo.append({"macro-F1": f1_score(y[te], p, average="macro"), "n_test": int(len(te)), "n_train": int(len(tr)), "fit": info})
                r = score(y, pred, g, names, finfo)
                if a.analysis == "replay":
                    r["window_predictions"] = {"pred": pred.tolist()}
                    res["window_index"] = {"y": y.tolist(), "subject": [names[i] for i in g], "start_sample": pos.tolist()}
                res["runs"][key] = r
                json.dump(res, open(path, "w"))
                print("%-10s %-14s %-18s seed %d  mF1 %.4f  (%.0f s)" % (a.analysis, split, mname, seed, r["macro-F1"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
