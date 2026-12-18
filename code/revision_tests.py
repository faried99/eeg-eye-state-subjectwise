"""Exploratory, added after the plan: tests on the revision runs (revision_runs.py).

equal     Per-subject macro-F1 (mean of seeds) under partitions B and D with thinned overlap windows (B', D') against the
          main partitions: B'-A, D'-C, interaction (D'-C)-(B'-A), and the 1D-CNN-BiLSTM minus EEGNet difference under D'
          and its change from A.
ablation  1D-CNN (no BiLSTM) against the 1D-CNN-BiLSTM and EEGNet under A and D, and the change in the 1D-CNN-BiLSTM
          minus 1D-CNN difference from A to D.
Tests as in supplement_tests.py (paired bootstrap, RandomState(2026), Wilcoxon). No multiple-comparison correction.
Usage: python revision_tests.py MAIN_RESULTS_DIR REVISION_RESULTS_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from supplement_tests import test
from partition_tests import LEARNED, A, B, C, D


def per_subject(runs, m):
    per = [r["per_subject_macroF1"] for k, r in runs.items() if k.split("|")[0] == m]
    subs = sorted(per[0]); assert all(sorted(p) == subs for p in per)
    return subs, np.array([[p[s] for p in per] for s in subs]).mean(1), len(per)


def main(mdir, rdir, out):
    V = {json.load(open(f))["variant"]: json.load(open(f)) for f in glob.glob(os.path.join(mdir, "variant_*.json"))}
    def merged(pattern):
        runs, info = {}, {"n_windows": {}, "leakage": {}}
        for f in sorted(glob.glob(os.path.join(rdir, pattern))):
            r = json.load(open(f)); runs.update(r["runs"]); info["n_windows"].update(r["n_windows"]); info["leakage"].update(r["leakage"])
        return runs, info
    R = {}
    eqB, iB = merged("equal_B_*/equal_B.json"); eqD, iD = merged("equal_D_*/equal_D.json")
    if eqB and eqD:
        E = {"windows_and_leakage": {"B'": iB, "D'": iD}, "tests": {}, "pooled_macroF1": {}}
        for m in LEARNED:
            s, a, _ = per_subject(V[A]["runs"], m); _, c, _ = per_subject(V[C]["runs"], m)
            sb, b, nb = per_subject(eqB, m); sd, d, nd = per_subject(eqD, m); assert s == sb == sd
            E["tests"][m] = {"B'-A": test(b - a), "D'-C": test(d - c), "(D'-C)-(B'-A)": test((d - c) - (b - a)), "n_seeds": [nb, nd]}
            E["pooled_macroF1"][m] = {"B'": [eqB[k]["macro-F1"] for k in eqB if k.startswith(m + "|")],
                                      "D'": [eqD[k]["macro-F1"] for k in eqD if k.startswith(m + "|")]}
        gap = lambda runs: per_subject(runs, "1D-CNN-BiLSTM")[1] - per_subject(runs, "EEGNet")[1]
        E["bilstm_minus_eegnet"] = {"D'": test(gap(eqD)), "D'-A": test(gap(eqD) - gap(V[A]["runs"]))}
        R["equal"] = E
    abA, iA = merged("ablation_A/ablation_A.json"); abD, iD2 = merged("ablation_D/ablation_D.json")
    if abA and abD:
        cnn = {p: per_subject(r, "1D-CNN")[1] for p, r in (("A", abA), ("D", abD))}
        bil = {p: per_subject(V[v]["runs"], "1D-CNN-BiLSTM")[1] for p, v in (("A", A), ("D", D))}
        eeg = {p: per_subject(V[v]["runs"], "EEGNet")[1] for p, v in (("A", A), ("D", D))}
        R["ablation"] = {"pooled_macroF1": {p: [r[k]["macro-F1"] for k in r] for p, r in (("A", abA), ("D", abD))},
                         "bilstm_minus_cnn": {p: test(bil[p] - cnn[p]) for p in "AD"},
                         "bilstm_minus_cnn_change_A_to_D": test((bil["D"] - cnn["D"]) - (bil["A"] - cnn["A"])),
                         "cnn_minus_eegnet": {p: test(cnn[p] - eeg[p]) for p in "AD"}}
    json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1)[:4000])


if __name__ == "__main__":
    main(*sys.argv[1:4])
