"""HFPC-001 full-cohort experiment: eyes-open vs eyes-closed classification on PhysioNet EEGMMIDB (S001-S109, runs R01/R02).

Implements the plan frozen on 2026-12-04 (hash 7acd043a24fb9c76) at its pre-registered cohort size. One script, one output
file (results.json); every number in the manuscript is read from that file by make_tables.py.

Usage: python run_experiment.py DATA_DIR OUT_DIR [--variants ...] [--seeds 42 52 62]
"""
import argparse, json, os, sys, time, hashlib, platform
import numpy as np
import mne
from scipy.signal import welch
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix
import torch, torch.nn as nn

FS = 160            # sampling rate of 106 of the 109 subjects; subjects recorded at another rate are excluded (declared)
WIN = 160           # 1-s windows
K = 10              # outer folds
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
mne.set_log_level("ERROR")
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
torch.use_deterministic_algorithms(True)


def load(data_dir, n_max=109):
    """Return per-subject continuous arrays: {subject: {0: eyes-open (ch, t), 1: eyes-closed (ch, t)}}, plus exclusions."""
    subj, excluded, chans = {}, {}, None
    for s in range(1, n_max + 1):
        runs = {}
        for label, r in ((0, "R01"), (1, "R02")):
            raw = mne.io.read_raw_edf(os.path.join(data_dir, "S%03d" % s, "S%03d%s.edf" % (s, r)), preload=True)
            if round(raw.info["sfreq"]) != FS:
                excluded["S%03d" % s] = "sampling rate %g Hz" % raw.info["sfreq"]; break
            names = [c.strip(".") for c in raw.ch_names]
            if chans is None: chans = names
            if names != chans:
                excluded["S%03d" % s] = "channel set differs"; break
            runs[label] = raw.get_data().astype(np.float32) * 1e6   # microvolts
        else:
            subj["S%03d" % s] = runs
    return subj, excluded, chans


def windows(subj, step):
    """Contiguous windows of WIN samples with the given step (WIN: no overlap; WIN//2: 50% overlap)."""
    X, y, g, pos = [], [], [], []
    for gi, (s, runs) in enumerate(sorted(subj.items())):
        for label, sig in runs.items():
            for i, start in enumerate(range(0, sig.shape[1] - WIN + 1, step)):
                X.append(sig[:, start:start + WIN]); y.append(label); g.append(gi); pos.append(start)
    return np.stack(X), np.array(y), np.array(g), np.array(pos)


def bandpower(X):
    f, p = welch(X, fs=FS, nperseg=WIN, axis=-1)
    return np.concatenate([np.log(p[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in BANDS.values()], axis=1)


class CNNBiLSTM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.25),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.25))
        self.lstm = nn.LSTM(64, 32, batch_first=True, bidirectional=True)
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        h, _ = self.lstm(self.conv(x).transpose(1, 2))
        return self.out(h.mean(1))


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018), kernel length FS/2."""
    def __init__(self, ch, F1=8, D=2, F2=16, k=80, drop=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop),
            nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, 1, ch, WIN)).shape[1]
        self.out = nn.Linear(n, 2)

    def forward(self, x):
        return self.out(self.net(x.unsqueeze(1)))


def train_deep(cls, Xtr, ytr, gtr, Xte, seed, grouped):
    """Adam, lr 1e-3, batch 64, at most 40 epochs, early stopping (patience 6) on an inner validation split that never
    touches the outer test fold: 10% of training subjects when grouped, else 10% of training windows."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    if grouped:
        us = np.unique(gtr); val_g = rng.choice(us, max(1, len(us) // 10), replace=False); val = np.isin(gtr, val_g)
    else:
        val = np.zeros(len(ytr), bool); val[rng.choice(len(ytr), len(ytr) // 10, replace=False)] = True
    mu = Xtr[~val].mean(axis=(0, 2), keepdims=True); sd = Xtr[~val].std(axis=(0, 2), keepdims=True) + 1e-6
    z = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    Xa, ya, Xv, yv = z(Xtr[~val]), torch.tensor(ytr[~val]), z(Xtr[val]), ytr[val]
    model = cls(Xtr.shape[1]); opt = torch.optim.Adam(model.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()
    best, best_state, bad = -1, None, 0
    for ep in range(40):
        model.train(); perm = torch.randperm(len(ya))
        for i in range(0, len(ya), 64):
            b = perm[i:i + 64]; opt.zero_grad(); lossf(model(Xa[b]), ya[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i + 512]) for i in range(0, len(Xv), 512)]).argmax(1).numpy()
        sc = f1_score(yv, pv, average="macro")
        if sc > best: best, best_state, bad = sc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6: break
    model.load_state_dict(best_state); model.eval(); Xt = z(Xte)
    with torch.no_grad():
        return torch.cat([model(Xt[i:i + 512]) for i in range(0, len(Xt), 512)]).argmax(1).numpy(), ep + 1


def classical(name, Ftr, ytr, gtr, Fte, seed, grouped):
    if name == "Random Forest":
        m = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=seed)
        return m.fit(Ftr, ytr).predict(Fte), {}
    if name == "SVM":   # RBF; C chosen by inner 3-fold CV on the training part only
        inner = GroupKFold(min(3, len(np.unique(gtr)))) if grouped else StratifiedKFold(3, shuffle=True, random_state=seed)
        best = None
        for C in (0.1, 1, 10):
            sc = []
            for a, b in inner.split(Ftr, ytr, gtr):
                m = make_pipeline(StandardScaler(), SVC(C=C, gamma="scale")).fit(Ftr[a], ytr[a])
                sc.append(f1_score(ytr[b], m.predict(Ftr[b]), average="macro"))
            if best is None or np.mean(sc) > best[0]: best = (np.mean(sc), C)
        m = make_pipeline(StandardScaler(), SVC(C=best[1], gamma="scale")).fit(Ftr, ytr)
        return m.predict(Fte), {"C": best[1]}
    if name == "LDA":   # alpha band power only, shrinkage LDA
        a = slice(2 * Ftr.shape[1] // 4, 3 * Ftr.shape[1] // 4)
        m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        return m.fit(Ftr[:, a], ytr).predict(Fte[:, a]), {}
    if name == "Majority":
        v = np.bincount(ytr).argmax(); return np.full(len(Fte), v), {}
    if name == "Stratified random":
        rng = np.random.RandomState(seed); return (rng.rand(len(Fte)) < ytr.mean()).astype(int), {}


MODELS = ["1D-CNN-BiLSTM", "EEGNet", "Random Forest", "SVM", "LDA", "Majority", "Stratified random"]
VARIANTS = {
    # name: (step, splitter kind, role)
    "Subject-wise, non-overlapping": (WIN, "group", "primary"),
    "Subject-wise, 50% overlap": (WIN // 2, "group", "control"),
    "Random, non-overlapping": (WIN, "random", "leakage control"),
    "Random, 50% overlap": (WIN // 2, "random", "leakage control"),
}


def shared_samples(pos_tr, g_tr, y_tr, pos_te, g_te, y_te):
    """Count test windows whose samples also appear in a training window of the same recording, and shared subjects."""
    tr = {}
    for p, g, y in zip(pos_tr, g_tr, y_tr): tr.setdefault((g, y), []).append(p)
    n = 0
    for p, g, y in zip(pos_te, g_te, y_te):
        ps = tr.get((g, y))
        if ps is not None and np.any(np.abs(np.array(ps) - p) < WIN): n += 1
    return n, len(set(g_tr) & set(g_te))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS)); ap.add_argument("--seeds", nargs="*", type=int, default=[42, 52, 62])
    ap.add_argument("--models", nargs="*", default=MODELS); ap.add_argument("--subjects", type=int, default=109)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); subj, excluded, chans = load(a.data, a.subjects); names = sorted(subj)
    print("subjects", len(subj), "excluded", excluded, flush=True)
    for vname in a.variants:
        step, kind, role = VARIANTS[vname]
        X, y, g, pos = windows(subj, step); F = bandpower(X)
        path = os.path.join(a.out, "variant_%s.json" % hashlib.md5(vname.encode()).hexdigest()[:8])
        res = json.load(open(path)) if os.path.exists(path) else {"variant": vname, "role": role, "step": step, "n_windows": int(len(y)),
               "n_subjects": len(subj), "runs": {}}
        for seed in a.seeds:
            splitter = GroupKFold(min(K, len(names))) if kind == "group" else KFold(K, shuffle=True, random_state=seed)
            # GroupKFold is deterministic; shuffle subject order by seed so folds differ across seeds.
            if kind == "group":
                perm = np.random.RandomState(seed).permutation(len(names)); gg = perm[g]
            else:
                gg = g
            folds = list(splitter.split(X, y, gg))
            for mname in a.models:
                key = "%s|%d" % (mname, seed)
                if key in res["runs"]: continue
                pred = np.full(len(y), -1); fold_scores, extra, leak = [], [], []
                for fi, (tr, te) in enumerate(folds):
                    if mname in ("1D-CNN-BiLSTM", "EEGNet"):
                        p, ep = train_deep(CNNBiLSTM if mname == "1D-CNN-BiLSTM" else EEGNet, X[tr], y[tr], g[tr], X[te], seed * 100 + fi, kind == "group")
                        info = {"epochs": ep}
                    else:
                        p, info = classical(mname, F[tr], y[tr], g[tr], F[te], seed * 100 + fi, kind == "group")
                    pred[te] = p; extra.append(info)
                    fold_scores.append({"macro-F1": f1_score(y[te], p, average="macro"), "n_test": int(len(te)), "n_train": int(len(tr))})
                    if mname == a.models[0]: leak.append(shared_samples(pos[tr], g[tr], y[tr], pos[te], g[te], y[te]))
                per_subject = {names[s]: f1_score(y[g == s], pred[g == s], average="macro") for s in np.unique(g)}
                res["runs"][key] = {
                    "macro-F1": f1_score(y, pred, average="macro"), "balanced accuracy": balanced_accuracy_score(y, pred),
                    "MCC": matthews_corrcoef(y, pred), "confusion": confusion_matrix(y, pred).tolist(),
                    "folds": fold_scores, "per_subject_macroF1": per_subject, "fit_info": extra}
                if leak: res.setdefault("leakage", {})[str(seed)] = {"shared_test_windows": int(sum(l[0] for l in leak)), "shared_subjects_max_per_fold": int(max(l[1] for l in leak))}
                json.dump(res, open(path, "w"), indent=1)
                print("%-32s %-18s seed %d  mF1 %.4f  (%.0f s)" % (vname, mname, seed, res["runs"][key]["macro-F1"], time.time() - t0), flush=True)
    meta = {"excluded": excluded, "subjects": names, "channels": chans, "fs": FS, "window": WIN, "folds": K,
            "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "mne": mne.__version__,
            "sklearn": __import__("sklearn").__version__, "numpy": np.__version__, "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(a.out, "meta_%s.json" % "_".join(hashlib.md5(v.encode()).hexdigest()[:8] for v in a.variants)), "w"), indent=1)


if __name__ == "__main__":
    main()
