"""Additional runs for the revision (exploratory, added after the plan).

equal     Partitions B and D with the 50% overlap windows thinned to the size of the non-overlapping set: from each
          recording a random subset (RandomState(seed + 7)) of as many overlapping windows as the recording has
          non-overlapping windows (60 or 61) is kept, so B and D train and test on 13,293 windows like A and C. The splits,
          models and seeds are those of run_experiment.py.
ablation  1D-CNN: the 1D-CNN-BiLSTM with the BiLSTM removed (convolutional blocks, mean over time, linear layer), under
          partitions A and D with the full window sets of run_experiment.py.

Output: one JSON per analysis and partition with the same fields as run_experiment.py, so partition_tests.py style
scripts can read it.
Usage: python revision_runs.py DATA_DIR OUT_DIR {equal,ablation} --partition {A,B,C,D} [--seeds 42 52 62] [--models ...]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiment as RE
import torch.nn as nn
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix

PART = {"A": "Subject-wise, non-overlapping", "B": "Subject-wise, 50% overlap", "C": "Random, non-overlapping", "D": "Random, 50% overlap"}


class CNN1D(nn.Module):
    """1D-CNN-BiLSTM without the BiLSTM: same convolutional blocks, mean over time, linear layer."""
    def __init__(self, ch):
        super().__init__()
        self.conv = RE.CNNBiLSTM(ch).conv
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        return self.out(self.conv(x).mean(2))


def thin(y, g, pos, seed):
    """Indices of a random subset of each recording with as many windows as the non-overlapping set has."""
    rng = np.random.RandomState(seed + 7); keep = []
    for key in sorted(set(zip(g.tolist(), y.tolist()))):
        idx = np.where((g == key[0]) & (y == key[1]))[0]
        n = (pos[idx].max() + RE.WIN) // RE.WIN
        keep.append(np.sort(rng.choice(idx, n, replace=False)))
    return np.concatenate(keep)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("analysis", choices=["equal", "ablation"])
    ap.add_argument("--partition", required=True, choices=list(PART)); ap.add_argument("--seeds", nargs="*", type=int, default=[42, 52, 62])
    ap.add_argument("--models", nargs="*", default=None); ap.add_argument("--subjects", type=int, default=109)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.analysis == "equal" and a.partition not in "BD": sys.exit("equal: partition B or D")
    if a.analysis == "ablation" and a.partition not in "AD": sys.exit("ablation: partition A or D")
    models = a.models or (["1D-CNN-BiLSTM", "EEGNet", "Random Forest", "SVM", "LDA"] if a.analysis == "equal" else ["1D-CNN"])
    vname = PART[a.partition]; step, kind, _ = RE.VARIANTS[vname]
    t0 = time.time(); subj, excluded, _ = RE.load(a.data, a.subjects); names = sorted(subj)
    X0, y0, g0, pos0 = RE.windows(subj, step)
    path = os.path.join(a.out, "%s_%s.json" % (a.analysis, a.partition))
    res = json.load(open(path)) if os.path.exists(path) else {"analysis": a.analysis, "variant": vname, "step": step,
                                                               "n_subjects": len(subj), "excluded": excluded, "runs": {}, "leakage": {}}
    print(a.analysis, vname, "subjects", len(subj), flush=True)
    for seed in a.seeds:
        sel = thin(y0, g0, pos0, seed) if a.analysis == "equal" else np.arange(len(y0))
        X, y, g, pos = X0[sel], y0[sel], g0[sel], pos0[sel]; F = RE.bandpower(X)
        res.setdefault("n_windows", {})[str(seed)] = int(len(y))
        if kind == "group":
            perm = np.random.RandomState(seed).permutation(len(names)); folds = list(GroupKFold(min(RE.K, len(names))).split(X, y, perm[g]))
        else:
            folds = list(KFold(RE.K, shuffle=True, random_state=seed).split(X, y))
        if str(seed) not in res["leakage"]:
            L = [RE.shared_samples(pos[tr], g[tr], y[tr], pos[te], g[te], y[te]) for tr, te in folds]
            res["leakage"][str(seed)] = {"shared_test_windows": int(sum(l[0] for l in L)), "shared_subjects_max_per_fold": int(max(l[1] for l in L))}
        for mname in models:
            key = "%s|%d" % (mname, seed)
            if key in res["runs"]: continue
            pred = np.full(len(y), -1); fold_scores, extra = [], []
            for fi, (tr, te) in enumerate(folds):
                if mname in ("1D-CNN-BiLSTM", "EEGNet", "1D-CNN"):
                    cls = {"1D-CNN-BiLSTM": RE.CNNBiLSTM, "EEGNet": RE.EEGNet, "1D-CNN": CNN1D}[mname]
                    p, ep = RE.train_deep(cls, X[tr], y[tr], g[tr], X[te], seed * 100 + fi, kind == "group"); info = {"epochs": ep}
                else:
                    p, info = RE.classical(mname, F[tr], y[tr], g[tr], F[te], seed * 100 + fi, kind == "group")
                pred[te] = p; extra.append(info)
                fold_scores.append({"macro-F1": f1_score(y[te], p, average="macro"), "n_test": int(len(te)), "n_train": int(len(tr))})
            res["runs"][key] = {"macro-F1": f1_score(y, pred, average="macro"), "balanced accuracy": balanced_accuracy_score(y, pred),
                                "MCC": matthews_corrcoef(y, pred), "confusion": confusion_matrix(y, pred).tolist(), "folds": fold_scores,
                                "per_subject_macroF1": {names[s]: f1_score(y[g == s], pred[g == s], average="macro") for s in np.unique(g)},
                                "fit_info": extra}
            json.dump(res, open(path, "w"), indent=1)
            print("%-9s %s %-14s seed %d  mF1 %.4f  (%.0f s)" % (a.analysis, a.partition, mname, seed, res["runs"][key]["macro-F1"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
