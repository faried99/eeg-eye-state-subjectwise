"""Figure 1: evaluation protocol diagram (black and white). Usage: python fig1_protocol.py NUMBERS_JSON OUT_DIR"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size": 6, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
N = json.load(open(sys.argv[1])); c = N["cohort"]; n = c["subjects_used"]; ex = len(c["excluded"] or {})
fig, ax = plt.subplots(figsize=(178 / 25.4, 78 / 25.4)); ax.set_xlim(0, 178); ax.set_ylim(0, 78); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, title, body, lw=0.6):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=lw))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontweight="bold")
    ax.text(x + w / 2, y + h - 6.3, body, ha="center", va="top", linespacing=1.4)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=7, shrinkA=0, shrinkB=0))


TOP, H = 49, 27
box(1, TOP, 41, H, "Data", "PhysioNet EEGMMIDB\nS001-S109, runs R01/R02\n64 channels, 160 Hz\nR01 eyes open (0)\nR02 eyes closed (1)\n%d used, %d excluded" % (n, ex))
box(46, TOP, 41, H, "Windowing", "1-s windows (160 samples)\nnon-overlapping (step 160)\nor 50% overlap (step 80)\nz-score and band power\nfitted on training folds")
box(91, TOP, 41, H, "Partitions (10-fold)", "A  subject-wise, step 160 *\nB  subject-wise, step 80\nC  window-random, step 160\nD  window-random, step 80\n* pre-specified primary")
box(136, TOP, 41, H, "Models", "1D-CNN-BiLSTM, EEGNet\n(raw z-scored windows)\nRandom Forest, RBF-SVM\n(log band power, 4 bands)\nLDA (alpha power)\nMajority, stratified random")
box(91, 3, 41, 40, "Leakage audit", "per split and seed:\ntest windows sharing\nsamples with a\ntraining window;\nsubjects on both sides")
box(136, 3, 41, 40, "Evaluation", "seeds 42, 52, 62\npooled out-of-fold macro-F1,\nbalanced accuracy, MCC\nper-subject macro-F1\nWilcoxon signed-rank,\nHolm over 3 comparisons\npaired bootstrap 95% CI\n(5,000 resamples of subjects)\nNadeau-Bengio corrected\nt-test over 30 fold scores")
for x in (42, 87, 132):
    arrow(x, TOP + H / 2, x + 4, TOP + H / 2)
arrow(111.5, TOP, 111.5, 43); arrow(156.5, TOP, 156.5, 43); arrow(132, 23, 136, 23)

# Lower left: which windows of three example subjects are tested under each partition (grey = test, white = training)
ax.add_patch(Rectangle((1, 3), 86, 40, fc="white", ec="black", lw=0.6))
ax.text(4, 41.0, "Test windows in one fold (3 subjects shown)", ha="left", va="top", fontweight="bold")
ax.add_patch(Rectangle((62, 37.9), 2.6, 1.8, fc="0.45", ec="black", lw=0.3)); ax.text(65.3, 38.8, "test", va="center")
ax.add_patch(Rectangle((72, 37.9), 2.6, 1.8, fc="white", ec="black", lw=0.3)); ax.text(75.3, 38.8, "training", va="center")
WW, WH = 3.0, 2.2


def recording(x0, y0, test, overlap):
    """Six non-overlapping windows, or eleven 50%-overlapping windows drawn in two staggered tiers."""
    if not overlap:
        for k in range(6):
            ax.add_patch(Rectangle((x0 + k * WW, y0 + 1.2), WW, WH, fc="0.45" if k in test else "white", ec="black", lw=0.3))
    else:
        for k in range(11):
            tier = k % 2; xx = x0 + k * WW / 2; yy = y0 + (2.4 if tier == 0 else 0)
            ax.add_patch(Rectangle((xx, yy), WW, WH, fc="0.45" if k in test else "white", ec="black", lw=0.3))


ROWS = [("A", False, [set(), set(), set(range(6))]), ("B", True, [set(), set(), set(range(11))]),
        ("C", False, [{1, 4}, {2}, {0, 5}]), ("D", True, [{3, 8}, {5}, {0, 9}])]
for r, (lab, ov, tests) in enumerate(ROWS):
    y0 = 26.4 - r * 7.4
    ax.text(4, y0 + 2.3, lab, va="center", fontweight="bold")
    for s, t in enumerate(tests):
        x0 = 14 + s * 24
        if r == 0: ax.text(x0 + 9, 33.6, "subject %d" % (s + 1), ha="center", va="center")
        recording(x0, y0, t, ov)
os.makedirs(sys.argv[2], exist_ok=True)
fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.pdf")); fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.png"), dpi=600)
