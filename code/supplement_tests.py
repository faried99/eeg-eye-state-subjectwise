"""Exploratory, added after the plan: Table S1 (all 20 tests between partitions) and the direct test of the change in
the 1D-CNN-BiLSTM minus EEGNet difference from partition A to partition D, also for each seed alone.

For each learning model the per-subject macro-F1 (mean of seeds 42, 52, 62) is compared between partitions (B-A, C-A, D-C)
and through the interaction contrast (D-C)-(B-A). Each contrast gets a paired percentile bootstrap over the 109 subjects
(5,000 resamples, RandomState(2026), as in partition_tests.py) and a two-sided Wilcoxon signed-rank test with the normal
approximation; Holm correction runs over the 20 Wilcoxon tests. Effect size r = |Z|/sqrt(n_nonzero) and matched-pairs
rank-biserial correlation, as in analyze.py.
Usage: python supplement_tests.py RESULTS_DIR OUT_JSON OUT_CSV
"""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from partition_tests import subj, LEARNED, A, B, C, D

CONTRASTS = ("B-A", "C-A", "D-C", "(D-C)-(B-A)")


def test(d):
    rng = np.random.RandomState(2026); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)])
    w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="approx")
    nz = d[d != 0]; ranks = stats.rankdata(np.abs(nz)); z = float(stats.norm.isf(w.pvalue / 2))
    return {"mean_diff": float(d.mean()), "boot_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "W": float(w.statistic), "Z": z, "p": float(w.pvalue), "n_nonzero": int(len(nz)), "r": z / np.sqrt(len(nz)),
            "rank_biserial": float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()),
            "subjects_up": int((d > 0).sum()), "subjects_down": int((d < 0).sum())}


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main(rdir, out_json, out_csv):
    V = {json.load(open(f))["variant"]: json.load(open(f)) for f in glob.glob(os.path.join(rdir, "variant_*.json"))}
    T = {}
    for m in LEARNED:
        s = {k: subj(V[p], m) for k, p in (("A", A), ("B", B), ("C", C), ("D", D))}
        assert all(s[k][0] == s["A"][0] for k in s)
        a, b, c, d = (s[k][1] for k in "ABCD")
        T[m] = dict(zip(CONTRASTS, (test(b - a), test(c - a), test(d - c), test((d - c) - (b - a)))))
    keys = [(m, k) for m in LEARNED for k in CONTRASTS]
    for (m, k), h in zip(keys, holm(np.array([T[m][k]["p"] for m, k in keys]))): T[m][k]["p_holm"] = float(h)
    gap = {p: subj(V[q], "1D-CNN-BiLSTM")[1] - subj(V[q], "EEGNet")[1] for p, q in (("A", A), ("D", D))}
    R = {"table_S1": T, "bilstm_minus_eegnet_change_A_to_D": test(gap["D"] - gap["A"]), "per_seed": {}}
    # Each seed alone (different fold assignments and network initialisations): C-A per model and the A-to-D change.
    for seed in (42, 52, 62):
        one = lambda p, m: np.array([V[p]["runs"]["%s|%d" % (m, seed)]["per_subject_macroF1"][k] for k in s["A"][0]])
        g1 = lambda p: one(p, "1D-CNN-BiLSTM") - one(p, "EEGNet")
        R["per_seed"][str(seed)] = {"C-A": {m: test(one(C, m) - one(A, m)) for m in LEARNED},
                                    "bilstm_minus_eegnet_change_A_to_D": test(g1(D) - g1(A))}
    json.dump(R, open(out_json, "w"), indent=1)
    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["model", "contrast", "mean_diff", "ci_low", "ci_high", "W", "Z", "r", "rank_biserial",
                                         "p", "p_holm", "subjects_up", "subjects_down"])
        for m, k in keys:
            t = T[m][k]
            wr.writerow([m, k, "%.3f" % t["mean_diff"], "%.3f" % t["boot_ci"][0], "%.3f" % t["boot_ci"][1], "%.0f" % t["W"],
                         "%.2f" % t["Z"], "%.2f" % t["r"], "%.2f" % t["rank_biserial"], "%.2g" % t["p"], "%.2g" % t["p_holm"],
                         t["subjects_up"], t["subjects_down"]])
    print(open(out_csv).read()); print(json.dumps(R["bilstm_minus_eegnet_change_A_to_D"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
