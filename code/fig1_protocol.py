"""Figure 1: evaluation protocol diagram. Usage: python fig1_protocol.py NUMBERS_JSON OUT_DIR"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 6, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
N = json.load(open(sys.argv[1])); c = N["cohort"]; n = c["subjects_used"]; ex = len(c["excluded"] or {})
fig, ax = plt.subplots(figsize=(178 / 25.4, 78 / 25.4)); ax.set_xlim(0, 178); ax.set_ylim(0, 78); ax.axis("off")


def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec="#333333", lw=0.6))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontweight="bold")
    ax.text(x + w / 2, y + h - 6.5, body, ha="center", va="top", linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333"))


box(1, 44, 42, 31, "Data", "PhysioNet EEGMMIDB\nS001-S109, runs R01/R02\n64 channels, 160 Hz\nR01 eyes open (0)\nR02 eyes closed (1)\n%d used, %d excluded" % (n, ex), "#E8F1FA")
box(46, 44, 41, 31, "Windowing", "1-s windows (160 samples)\nnon-overlapping (step 160)\nor 50% overlap (step 80)\nz-score and band power\nfitted on training folds", "#E8F1FA")
box(90, 44, 42, 31, "Partitions (10-fold)", "A  subject-wise, step 160 *\nB  subject-wise, step 80\nC  window-random, step 160\nD  window-random, step 80\n* pre-specified primary", "#FFF4E0")
box(135, 44, 42, 31, "Models", "1D-CNN-BiLSTM, EEGNet\n(raw z-scored windows)\nRandom Forest, RBF-SVM\n(log band power, 4 bands)\nLDA (alpha power)\nMajority, stratified random", "#E9F5EE")
box(60, 4, 90, 31, "Evaluation (seeds 42, 52, 62)", "Pooled out-of-fold macro-F1, balanced accuracy, MCC\nPer-subject macro-F1 (mean over seeds)\nWilcoxon signed-rank, Holm over 3 comparisons\nPaired bootstrap 95% CI (5,000 resamples over subjects)\nNadeau-Bengio corrected t-test over 30 fold scores", "#F3ECF7")
arrow(43.5, 59.5, 45.5, 59.5); arrow(87.5, 59.5, 89.5, 59.5); arrow(132.5, 59.5, 134.5, 59.5); arrow(156, 43, 150.5, 30)
ax.text(4, 28, "Leakage audit per split:\ntest windows sharing samples\nwith a training window,\nsubjects on both sides", va="top", fontsize=6.5, color="#444444")
os.makedirs(sys.argv[2], exist_ok=True)
fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.pdf")); fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.png"), dpi=600)
