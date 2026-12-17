"""Exploratory, added after the plan: per-subject paired differences between partitions.

For each learning model, the per-subject macro-F1 (mean of seeds 42, 52, 62) under one partition is compared with the same
subject under another, with a paired percentile bootstrap over the 109 subjects (5,000 resamples, RandomState(2026) as in
analyze.py) and a two-sided Wilcoxon signed-rank test. No correction for multiple comparisons: the results describe size
and direction only.
Usage: python partition_tests.py RESULTS_DIR OUT_JSON
"""
import json, glob, os, sys
import numpy as np
from scipy import stats

SEEDS = [42, 52, 62]
LEARNED = ["1D-CNN-BiLSTM", "EEGNet", "Random Forest", "SVM", "LDA"]
A, B, C, D = "Subject-wise, non-overlapping", "Subject-wise, 50% overlap", "Random, non-overlapping", "Random, 50% overlap"


def subj(v, m):
    per = [v["runs"]["%s|%d" % (m, s)]["per_subject_macroF1"] for s in SEEDS]
    subs = sorted(per[0]); return subs, np.array([[p[s] for p in per] for s in subs]).mean(1)


def paired(d):
    rng = np.random.RandomState(2026); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)])
    w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="approx")
    return {"mean_diff": float(d.mean()), "boot_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "subjects_up": int((d > 0).sum()), "subjects_down": int((d < 0).sum()), "wilcoxon_p": float(w.pvalue), "n": len(d)}


def main(rdir, out):
    V = {json.load(open(f))["variant"]: json.load(open(f)) for f in glob.glob(os.path.join(rdir, "variant_*.json"))}
    R = {"partition_change": {}, "bilstm_minus_eegnet": {}, "gain_difference_A_to_C": {}}
    for m in LEARNED:
        s = {p: subj(V[p], m) for p in (A, B, C, D)}
        assert all(s[p][0] == s[A][0] for p in s)
        R["partition_change"][m] = {k: paired(s[x][1] - s[y][1]) for k, x, y in (("B-A", B, A), ("C-A", C, A), ("D-C", D, C))}
    for p, k in ((A, "A"), (C, "C"), (D, "D")):
        R["bilstm_minus_eegnet"][k] = paired(subj(V[p], "1D-CNN-BiLSTM")[1] - subj(V[p], "EEGNet")[1])
    gain = {m: subj(V[C], m)[1] - subj(V[A], m)[1] for m in LEARNED}
    for m in ("1D-CNN-BiLSTM", "SVM", "Random Forest"):
        R["gain_difference_A_to_C"]["%s minus EEGNet" % m] = paired(gain[m] - gain["EEGNet"])
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
