"""Sample exposure of test windows (audit step 2), from window identifiers only.

Rebuilds the windows and fold assignments of partitions A-D and of the thinned sets B' and D' from the recording
lengths in results/data_check.json, checks that the shared-window counts match the stored leakage counts, and
computes for every test window the fraction of its samples that lie inside a training window of the same recording.
Usage: python exposure.py RESULTS_DIR OUT_JSON
"""
import json, os, sys
import numpy as np
from sklearn.model_selection import GroupKFold, KFold

WIN, K, SEEDS = 160, 10, [42, 52, 62]
R = sys.argv[1]
files = json.load(open(os.path.join(R, "data_check.json")))["files"]
length = {(f["subject"], 0 if f["run"] == "R01" else 1): f["n_samples"] for f in files}
names = sorted({s for s, _ in length})


def windows(step):
    y, g, pos = [], [], []
    for gi, s in enumerate(names):
        for label in (0, 1):
            for start in range(0, length[(s, label)] - WIN + 1, step):
                y.append(label); g.append(gi); pos.append(start)
    return np.array(y), np.array(g), np.array(pos)


def thin(y, g, pos, seed):
    rng = np.random.RandomState(seed + 7); keep = []
    for key in sorted(set(zip(g.tolist(), y.tolist()))):
        idx = np.where((g == key[0]) & (y == key[1]))[0]
        n = (pos[idx].max() + WIN) // WIN
        keep.append(np.sort(rng.choice(idx, n, replace=False)))
    return np.concatenate(keep)


def folds(n, g, kind, seed):
    if kind == "group":
        perm = np.random.RandomState(seed).permutation(len(names))
        return list(GroupKFold(K).split(np.zeros(n), None, perm[g]))
    return list(KFold(K, shuffle=True, random_state=seed).split(np.zeros(n)))


def exposure(y, g, pos, fl):
    """Per test window: fraction of its samples covered by training windows of the same recording."""
    frac = np.zeros(len(y)); rec = g * 2 + y
    for tr, te in fl:
        cover = {}
        for r, p in zip(rec[tr], pos[tr]):
            cover.setdefault(r, []).append(p)
        for i in te:
            ps = cover.get(rec[i])
            if ps is None: continue
            m = np.zeros(WIN, bool)
            for p in ps:
                lo, hi = max(p, pos[i]), min(p, pos[i]) + WIN
                if lo < hi and abs(p - pos[i]) < WIN: m[lo - pos[i]:hi - pos[i]] = True
            frac[i] = m.mean()
    return frac


def stored(path, seed):
    d = json.load(open(path)); return d["leakage"][str(seed)]["shared_test_windows"]


main = {json.load(open(os.path.join(R, "main", f)))["variant"]: os.path.join(R, "main", f)
        for f in os.listdir(os.path.join(R, "main")) if f.startswith("variant_")}
PART = {"A": ("Subject-wise, non-overlapping", WIN, "group"), "B": ("Subject-wise, 50% overlap", WIN // 2, "group"),
        "C": ("Random, non-overlapping", WIN, "random"), "D": ("Random, 50% overlap", WIN // 2, "random")}
out = {}
for lab, thinned in [("A", 0), ("B", 0), ("C", 0), ("D", 0), ("B'", 1), ("D'", 1)]:
    vname, step, kind = PART[lab[0]]
    y0, g0, pos0 = windows(step)
    out[lab] = {}
    for seed in SEEDS:
        sel = thin(y0, g0, pos0, seed) if thinned else np.arange(len(y0))
        y, g, pos = y0[sel], g0[sel], pos0[sel]
        fl = folds(len(y), g, kind, seed)
        f = exposure(y, g, pos, fl)
        ref = stored(os.path.join(R, "revision", "equal_%s_%d" % (lab[0], seed), "equal_%s.json" % lab[0]), seed) if thinned \
            else stored(main[vname], seed)
        assert int((f > 0).sum()) == ref, (lab, seed, int((f > 0).sum()), ref)
        out[lab][str(seed)] = {"n_windows": int(len(y)), "shared_windows": int((f > 0).sum()),
                               "shared_window_rate": float((f > 0).mean()), "sample_exposure_rate": float(f.mean()),
                               "fully_exposed_windows": int((f == 1).sum())}
        print(lab, seed, out[lab][str(seed)], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
