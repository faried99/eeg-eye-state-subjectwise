"""Exploratory, added after the plan: EEGNet against the two band-power models under partition A.

The pre-specified tests in analyze.py compare the 1D-CNN-BiLSTM with each rival. This script applies the same three tests
(Wilcoxon signed-rank on per-subject macro-F1 with Holm correction, paired percentile bootstrap with 5,000 resamples and
RandomState(2026), Nadeau-Bengio corrected resampled t-test on the 30 fold-level differences) to EEGNet against Random
Forest and SVM, with Holm correction over these two comparisons. It also recomputes the 1D-CNN-BiLSTM tests as a check that
the numbers match numbers.json.
Usage: python eegnet_tests.py RESULTS_DIR OUT_JSON
"""
import json, glob, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import subj_matrix, nadeau_bengio, holm, SEEDS, PRIMARY


def compare(P, a, b):
    _, xa = subj_matrix(P, a); _, xb = subj_matrix(P, b); d = xa - xb
    w = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided", method="approx")
    n = int(np.sum(d != 0)); z = float(w.zstatistic)
    ranks = stats.rankdata(np.abs(d[d != 0]))
    rbc = float((ranks[d[d != 0] > 0].sum() - ranks[d[d != 0] < 0].sum()) / ranks.sum())
    rng = np.random.RandomState(2026); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)])
    fa = [x for s in SEEDS for x in P["runs"]["%s|%d" % (a, s)]["folds"]]
    fb = [x for s in SEEDS for x in P["runs"]["%s|%d" % (b, s)]["folds"]]
    t, pt, df = nadeau_bengio(fa, fb)
    return {"n_subjects": len(d), "n_nonzero": n, "mean_diff": float(d.mean()), "W": float(w.statistic), "p": float(w.pvalue),
            "Z": z, "r": abs(z) / np.sqrt(n), "rank_biserial": rbc,
            "boot_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "subjects_better": int(np.sum(d > 0)), "subjects_worse": int(np.sum(d < 0)), "nb_t": t, "nb_p": pt, "nb_df": df}


def with_holm(res):
    keys = list(res)
    for k, a in zip(keys, holm(np.array([res[k]["p"] for k in keys]))): res[k]["p_holm"] = float(a)
    for k, a in zip(keys, holm(np.array([res[k]["nb_p"] for k in keys]))): res[k]["nb_p_holm"] = float(a)
    return res


def main(rdir, out):
    V = {json.load(open(f))["variant"]: json.load(open(f)) for f in glob.glob(os.path.join(rdir, "variant_*.json"))}
    P = V[PRIMARY]
    R = {"eegnet_vs_feature_models": with_holm({r: compare(P, "EEGNet", r) for r in ("Random Forest", "SVM")}),
         "check_bilstm_vs_rivals": with_holm({r: compare(P, "1D-CNN-BiLSTM", r) for r in ("Random Forest", "SVM", "EEGNet")})}
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
