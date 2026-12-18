"""Statistics, tables and figures for HFPC-001 from the full-cohort results (results/variant_*.json).

Every number the manuscript reports is written to numbers.json by this script; the text quotes only those values.
Usage: python analyze.py RESULTS_DIR OUT_DIR
"""
import json, glob, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
OI = {"1D-CNN-BiLSTM": "#0072B2", "EEGNet": "#E69F00", "Random Forest": "#009E73", "SVM": "#D55E00", "LDA": "#CC79A7",
      "Majority": "#777777", "Stratified random": "#AAAAAA"}
MK = {"1D-CNN-BiLSTM": "o", "EEGNet": "s", "Random Forest": "^", "SVM": "D", "LDA": "v", "Majority": "x", "Stratified random": "+"}
MODELS = ["1D-CNN-BiLSTM", "EEGNet", "Random Forest", "SVM", "LDA", "Majority", "Stratified random"]
LEARNED = MODELS[:5]
ORDER = ["Subject-wise, non-overlapping", "Subject-wise, 50% overlap", "Random, non-overlapping", "Random, 50% overlap"]
SEEDS = [42, 52, 62]
PRIMARY, PROPOSED, RIVALS = ORDER[0], "1D-CNN-BiLSTM", ["Random Forest", "SVM", "EEGNet"]


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (len(ps) - i) * ps[k])); adj[k] = run
    return adj


def subj_matrix(v, model):
    """Per-subject macro-F1 averaged over seeds -> (subjects, values)."""
    per = [v["runs"]["%s|%d" % (model, s)]["per_subject_macroF1"] for s in SEEDS]
    subs = sorted(per[0]); return subs, np.array([[p[s] for p in per] for s in subs]).mean(1)


def nadeau_bengio(a, b):
    """Corrected resampled t-test over the K x seeds fold-level scores (Nadeau and Bengio, 2003)."""
    d = np.array([x["macro-F1"] - y["macro-F1"] for x, y in zip(a, b)]); J = len(d)
    ratio = np.mean([x["n_test"] / x["n_train"] for x in a])
    var = d.var(ddof=1) * (1 / J + ratio)
    t = d.mean() / np.sqrt(var) if var > 0 else 0.0
    return float(t), float(2 * stats.t.sf(abs(t), J - 1)), J - 1


def main(rdir, out):
    os.makedirs(out, exist_ok=True)
    V = {json.load(open(f))["variant"]: json.load(open(f)) for f in glob.glob(os.path.join(rdir, "variant_*.json"))}
    meta = [json.load(open(f)) for f in glob.glob(os.path.join(rdir, "meta_*.json"))]
    N = {"cohort": {"subjects_used": V[PRIMARY]["n_subjects"], "excluded": meta[0]["excluded"] if meta else None,
                    "windows": {k: V[k]["n_windows"] for k in V}, "env": meta[0] if meta else None}}
    # Table 1 / 2: pooled out-of-fold metrics per variant, mean and SD over seeds
    tab = {}
    for vn, v in V.items():
        tab[vn] = {}
        for m in MODELS:
            r = [v["runs"]["%s|%d" % (m, s)] for s in SEEDS if "%s|%d" % (m, s) in v["runs"]]
            if not r:
                tab[vn][m] = None; continue
            tab[vn][m] = {"n_seeds": len(r), "seeds_done": [s for s in SEEDS if "%s|%d" % (m, s) in v["runs"]]}
            tab[vn][m].update({k: {"mean": float(np.mean([x[k] for x in r])), "sd": float(np.std([x[k] for x in r], ddof=1)),
                              "seeds": [float(x[k]) for x in r]} for k in ("macro-F1", "balanced accuracy", "MCC")})
        tab[vn]["leakage"] = v.get("leakage")
    N["table"] = tab
    # Subject coverage audit: every subject must be scored exactly once per model, seed and variant
    used = set(meta[0]["subjects"]) if meta and "subjects" in meta[0] else None
    cov = {}
    for vn, v in V.items():
        cnt = {k: len(r["per_subject_macroF1"]) for k, r in v["runs"].items()}
        ids = {k: sorted(r["per_subject_macroF1"]) for k, r in v["runs"].items()}
        same = all(i == ids[next(iter(ids))] for i in ids.values())
        cov[vn] = {"min_subjects_scored": min(cnt.values()), "max_subjects_scored": max(cnt.values()), "identical_subject_sets": same,
                   "matches_loaded_subjects": (set(ids[next(iter(ids))]) == used) if used else None,
                   "folds_per_run": sorted({len(r["folds"]) for r in v["runs"].values()}),
                   "test_windows_sum_equals_total": all(sum(f["n_test"] for f in r["folds"]) == v["n_windows"] for r in v["runs"].values())}
    N["coverage"] = cov
    # Pre-registered tests on the primary variant
    P = V[PRIMARY]; subs, prop = subj_matrix(P, PROPOSED); tests = {}; raw_p = []
    for r in RIVALS:
        _, riv = subj_matrix(P, r); d = prop - riv
        w = stats.wilcoxon(prop, riv, zero_method="wilcox", alternative="two-sided", method="approx")
        n = int(np.sum(d != 0)); z = float(w.zstatistic) if hasattr(w, "zstatistic") else float(stats.norm.isf(w.pvalue / 2)) * np.sign(np.median(d))
        rp = np.where(d > 0, 1, np.where(d < 0, -1, 0)); ranks = stats.rankdata(np.abs(d[d != 0]))
        rbc = float((ranks[d[d != 0] > 0].sum() - ranks[d[d != 0] < 0].sum()) / ranks.sum())
        rng = np.random.RandomState(2026); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)])
        f_a = [x for s in SEEDS for x in P["runs"]["%s|%d" % (PROPOSED, s)]["folds"]]
        f_b = [x for s in SEEDS for x in P["runs"]["%s|%d" % (r, s)]["folds"]]
        t, pt, df = nadeau_bengio(f_a, f_b)
        tests[r] = {"n_subjects": len(d), "n_nonzero": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                    "W": float(w.statistic), "p": float(w.pvalue), "Z": z, "r": abs(z) / np.sqrt(n), "rank_biserial": rbc,
                    "boot_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "subjects_better": int(np.sum(d > 0)), "subjects_worse": int(np.sum(d < 0)),
                    "nb_t": t, "nb_p": pt, "nb_df": df}
        raw_p.append(w.pvalue)
    for r, a in zip(RIVALS, holm(np.array(raw_p))): tests[r]["p_holm"] = float(a)
    nb_adj = holm(np.array([tests[r]["nb_p"] for r in RIVALS]))
    for r, a in zip(RIVALS, nb_adj): tests[r]["nb_p_holm"] = float(a)
    N["tests_primary"] = tests
    # Exploratory: Friedman over the five learned models, per-subject scores
    M = np.column_stack([subj_matrix(P, m)[1] for m in LEARNED]); fr = stats.friedmanchisquare(*M.T)
    N["friedman_exploratory"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "df": len(LEARNED) - 1, "n": M.shape[0],
                                 "mean_ranks": dict(zip(LEARNED, stats.rankdata(-M, axis=1).mean(0).tolist()))}
    N["per_subject_spread"] = {m: {"median": float(np.median(subj_matrix(P, m)[1])), "q1": float(np.percentile(subj_matrix(P, m)[1], 25)),
                                   "q3": float(np.percentile(subj_matrix(P, m)[1], 75)), "min": float(subj_matrix(P, m)[1].min()),
                                   "max": float(subj_matrix(P, m)[1].max()), "share_above_0.9": float(np.mean(subj_matrix(P, m)[1] > 0.9)),
                                   "share_at_or_below_0.5": float(np.mean(subj_matrix(P, m)[1] <= 0.5))} for m in LEARNED}
    # Inflation relative to the primary variant
    infl = {}
    for vn in ORDER[1:]:
        infl[vn] = {m: ({"delta_mean": tab[vn][m]["macro-F1"]["mean"] - tab[PRIMARY][m]["macro-F1"]["mean"], "n_seeds": tab[vn][m]["n_seeds"]} if tab.get(vn, {}).get(m) else None) for m in LEARNED}
    N["inflation"] = infl
    json.dump(N, open(os.path.join(out, "numbers.json"), "w"), indent=1)

    # Figure 2: macro-F1 per variant and model (seed points + mean)
    fig, ax = plt.subplots(figsize=(178 / 25.4, 70 / 25.4), layout="constrained")
    w = 0.13
    for j, m in enumerate(LEARNED + ["Majority"]):
        for i, vn in enumerate(ORDER):
            if not tab[vn][m]: continue
            x = i + (j - 2.5) * w; vals = tab[vn][m]["macro-F1"]["seeds"]
            ax.scatter([x] * len(vals), vals, s=8, color=OI[m], marker=MK[m], alpha=0.55, linewidths=0.6)
            ax.plot([x - w / 2.5, x + w / 2.5], [np.mean(vals)] * 2, color=OI[m], lw=1.4)
        ax.scatter([], [], color=OI[m], marker=MK[m], label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels([v.replace(", ", ",\n") for v in ORDER])
    ax.axvspan(-0.5, 1.5, color="#f2f2f2", zorder=-1); ax.text(0.5, 0.995, "subject-disjoint folds", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
    ax.text(2.5, 0.995, "windows of one subject on both sides", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
    ax.set_ylabel("Macro-F1 (pooled out-of-fold)"); ax.set_xlim(-0.5, 3.5); ax.set_ylim(top=1.0); ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.savefig(os.path.join(out, "fig2_partition_inflation.pdf")); fig.savefig(os.path.join(out, "fig2_partition_inflation.png"), dpi=600); plt.close(fig)

    # Figure 3: per-subject macro-F1, (a) five models under the primary protocol, (b) three models under the four partitions
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(178 / 25.4, 118 / 25.4), layout="constrained")
    data = [subj_matrix(P, m)[1] for m in LEARNED]
    ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": "black"})
    rng = np.random.RandomState(0)
    for i, (m, d) in enumerate(zip(LEARNED, data)):
        ax.scatter(i + 1 + rng.uniform(-0.18, 0.18, len(d)), d, s=5, color=OI[m], marker=MK[m], alpha=0.6, linewidths=0.4)
    ax.axhline(0.5, color="#777777", ls="--", lw=0.8); ax.text(5.45, 0.5, "chance-level\nmacro-F1 for a\nbalanced guess", fontsize=6, va="center")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(LEARNED); ax.set_ylabel("Per-subject macro-F1 (mean of 3 seeds)"); ax.set_xlim(0.4, 6.3)
    ax.set_title("(a) Partition A, five learning models", loc="left")
    three = ["1D-CNN-BiLSTM", "EEGNet", "SVM"]; w = 0.25
    for j, m in enumerate(three):
        pos = [i + (j - 1) * w for i in range(4)]
        bp = bx.boxplot([subj_matrix(V[vn], m)[1] for vn in ORDER], positions=pos, widths=w * 0.85, showfliers=False,
                        patch_artist=True, medianprops={"color": "black"})
        for b in bp["boxes"]: b.set(facecolor="white", edgecolor=OI[m], linewidth=1.0)
        for k in ("whiskers", "caps"):
            for ln in bp[k]: ln.set(color=OI[m], linewidth=0.8)
        bx.plot([], [], color=OI[m], lw=1.2, label=m)
    bx.axvspan(-0.5, 1.5, color="#f2f2f2", zorder=-1)
    bx.axhline(0.5, color="#777777", ls="--", lw=0.8)
    bx.set_xticks(range(4)); bx.set_xticklabels(["A. " + ORDER[0].replace(", ", ",\n"), "B. " + ORDER[1].replace(", ", ",\n"),
                                                 "C. " + ORDER[2].replace(", ", ",\n"), "D. " + ORDER[3].replace(", ", ",\n")])
    bx.set_xlim(-0.5, 3.5); bx.set_ylabel("Per-subject macro-F1 (mean of 3 seeds)")
    bx.set_title("(b) Three models under the four partitions", loc="left"); bx.legend(ncol=3, loc="lower right", frameon=False)
    fig.savefig(os.path.join(out, "fig3_per_subject.pdf")); fig.savefig(os.path.join(out, "fig3_per_subject.png"), dpi=600); plt.close(fig)

    # Figure 4: confusion matrices (primary, summed over seeds), counts and row percentages
    fig, axs = plt.subplots(1, 3, figsize=(178 / 25.4, 58 / 25.4), layout="constrained")
    for ax, m in zip(axs, [PROPOSED, "Random Forest", "EEGNet"]):
        C = np.sum([P["runs"]["%s|%d" % (m, s)]["confusion"] for s in SEEDS], axis=0); R = C / C.sum(1, keepdims=True)
        ax.imshow(R, cmap="cividis", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, "%d\n%.1f%%" % (C[i, j], 100 * R[i, j]), ha="center", va="center", color="white" if R[i, j] < 0.6 else "black", fontsize=7)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["open", "closed"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["open", "closed"])
        ax.set_xlabel("Predicted"); ax.set_title(m)
        ax.spines[:].set_visible(False)
    axs[0].set_ylabel("True eye state")
    fig.savefig(os.path.join(out, "fig4_confusion.pdf")); fig.savefig(os.path.join(out, "fig4_confusion.png"), dpi=600); plt.close(fig)

    # Figure 5: paired per-subject difference, proposed minus each rival, sorted
    fig, axs = plt.subplots(1, 3, figsize=(178 / 25.4, 55 / 25.4), layout="constrained", sharey=True)
    for ax, r in zip(axs, RIVALS):
        d = np.sort(prop - subj_matrix(P, r)[1]); ax.bar(range(len(d)), d, width=1.0, color=np.where(d > 0, OI[PROPOSED], OI[r]))
        ax.axhline(0, color="black", lw=0.6); ax.set_title("1D-CNN-BiLSTM minus %s" % r); ax.set_xlabel("Subjects (sorted)"); ax.set_xticks([])
        t = tests[r]; ax.text(0.02, 0.97, "mean %+.3f\nHolm p = %.3g" % (t["mean_diff"], t["p_holm"]), transform=ax.transAxes, va="top", fontsize=6.5)
    axs[0].set_ylabel("Difference in macro-F1")
    fig.savefig(os.path.join(out, "fig5_paired_differences.pdf")); fig.savefig(os.path.join(out, "fig5_paired_differences.png"), dpi=600); plt.close(fig)
    print(json.dumps({k: N[k] for k in ("tests_primary", "friedman_exploratory", "inflation")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
