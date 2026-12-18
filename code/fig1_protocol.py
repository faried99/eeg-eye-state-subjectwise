"""Figure 1: evaluation protocol diagram (black and white). Usage: python fig1_protocol.py NUMBERS_JSON OUT_DIR

Drawn at the printed width of 160 mm with 7.5-pt text, so the figure needs no scaling on the page.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FONT = 7.5
plt.rcParams.update({"font.size": FONT, "font.family": "Liberation Sans", "pdf.fonttype": 42})
N = json.load(open(sys.argv[1])); c = N["cohort"]; n = c["subjects_used"]; ex = len(c["excluded"] or {})
W, H = 160, 86
fig, ax = plt.subplots(figsize=(W / 25.4, H / 25.4)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
LINE = FONT * 1.35 * 25.4 / 72          # line height in mm
boxes = []                               # (text artist, box extent) for the fit check


def box(x, y, w, h, title, body):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=0.6))
    t1 = ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontweight="bold")
    t2 = ax.text(x + w / 2, y + h - 1.8 - LINE - 1.0, body, ha="center", va="top", linespacing=1.35)
    boxes.extend([(t1, (x, y, w, h)), (t2, (x, y, w, h))])


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=7, shrinkA=0, shrinkB=0))


BW, GAP = 36.5, 4.0
X = [0.5 + i * (BW + GAP) for i in range(4)]
TOP, TH = 54, 31.5
box(X[0], TOP, BW, TH, "Data", "PhysioNet EEGMMIDB\nS001-S109, R01/R02\n64 channels, 160 Hz\nR01 eyes open (0)\nR02 eyes closed (1)\n%d used, %d excluded" % (n, ex))
box(X[1], TOP, BW, TH, "Windowing", "1-s windows\n(160 samples)\nstep 160: no overlap\nstep 80: 50% overlap\nz-score and band power\nfitted on training folds")
box(X[2], TOP, BW, TH, "Partitions (10-fold)", "A  subject-wise, 160 *\nB  subject-wise, 80\nC  window-level, 160\nD  window-level, 80\n(step in samples)\n* pre-specified primary")
box(X[3], TOP, BW, TH, "Models", "1D-CNN-BiLSTM, EEGNet\n(raw z-scored windows)\nRandom Forest, SVM\n(log band power)\nLDA (alpha power)\nMajority, stratified")
BH = 47.5
box(X[2], 0.5, BW, BH, "Leakage audit", "per split and seed:\ntest windows sharing\nsamples with training;\nshare of test samples\ninside training\nwindows; subjects on\nboth sides")
box(X[3], 0.5, BW, BH, "Evaluation", "seeds 42, 52, 62\npooled macro-F1,\nbalanced accuracy, MCC\nper-subject macro-F1\nWilcoxon, Holm\npaired bootstrap 95% CI\n(5,000 subject\nresamples)\ncorrected t-test\n(30 fold scores)")
for i in range(3):
    arrow(X[i] + BW, TOP + TH / 2, X[i + 1], TOP + TH / 2)
arrow(X[2] + BW / 2, TOP, X[2] + BW / 2, 0.5 + BH); arrow(X[3] + BW / 2, TOP, X[3] + BW / 2, 0.5 + BH)
arrow(X[2] + BW, 0.5 + BH / 2, X[3], 0.5 + BH / 2)

# Lower left: which windows of three example subjects are tested under each partition (grey = test, white = training)
LW = X[1] + BW - X[0]
ax.add_patch(Rectangle((X[0], 0.5), LW, BH, fc="white", ec="black", lw=0.6))
ax.text(X[0] + 2.5, 0.5 + BH - 1.8, "Test windows in one fold (3 subjects)", ha="left", va="top", fontweight="bold")
ly = 0.5 + BH - 1.8 - LINE - 1.6
for k, (fc, lab) in enumerate((("0.45", "test"), ("white", "training"))):
    x = X[0] + 2.5 + k * 16
    ax.add_patch(Rectangle((x, ly - 1.0), 3.0, 2.0, fc=fc, ec="black", lw=0.3)); ax.text(x + 4.0, ly, lab, va="center")
WW, WH = 3.4, 2.4


def recording(x0, y0, test, overlap):
    """Six non-overlapping windows, or eleven 50%-overlapping windows drawn in two staggered tiers."""
    if not overlap:
        for k in range(6):
            ax.add_patch(Rectangle((x0 + k * WW, y0 + 1.3), WW, WH, fc="0.45" if k in test else "white", ec="black", lw=0.3))
    else:
        for k in range(11):
            tier = k % 2; xx = x0 + k * WW / 2; yy = y0 + (2.6 if tier == 0 else 0)
            ax.add_patch(Rectangle((xx, yy), WW, WH, fc="0.45" if k in test else "white", ec="black", lw=0.3))


ROWS = [("A", False, [set(), set(), set(range(6))]), ("B", True, [set(), set(), set(range(11))]),
        ("C", False, [{1, 4}, {2}, {0, 5}]), ("D", True, [{3, 8}, {5}, {0, 9}])]
for r, (lab, ov, tests) in enumerate(ROWS):
    y0 = 26.0 - r * 8.0
    ax.text(X[0] + 3.0, y0 + 2.5, lab, va="center", fontweight="bold")
    for s, t in enumerate(tests):
        x0 = X[0] + 9.5 + s * 23.0
        if r == 0: ax.text(x0 + 10.2, 33.8, "subject %d" % (s + 1), ha="center", va="center")
        recording(x0, y0, t, ov)
        assert x0 + 6 * WW <= X[0] + LW - 1

# Every text block must sit inside its box with a margin of at least 1 mm.
fig.canvas.draw(); inv = ax.transData.inverted()
for t, (x, y, w, h) in boxes:
    (x0, y0), (x1, y1) = inv.transform(t.get_window_extent())
    assert x0 >= x + 1 and x1 <= x + w - 1 and y0 >= y + 1, (t.get_text()[:30], round(x0 - x, 1), round(x + w - x1, 1), round(y0 - y, 1))
os.makedirs(sys.argv[2], exist_ok=True)
fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.pdf")); fig.savefig(os.path.join(sys.argv[2], "fig1_protocol.png"), dpi=600)
