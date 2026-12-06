"""Per-file data check of the EEGMMIDB baseline runs: header sampling rate, length, channels, exact zeros, flat channels,
and SHA-256 compared with the PhysioNet checksum list when it can be downloaded.

Usage: python data_check.py DATA_DIR OUT_JSON [PHYSIONET_SHA256SUMS]
"""
import hashlib, json, os, sys
import numpy as np
import mne

mne.set_log_level("ERROR")
data, out = sys.argv[1], sys.argv[2]
ref = {}
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    for line in open(sys.argv[3]):
        p = line.split()
        if len(p) == 2: ref[p[1].lstrip("*").split("/")[-1]] = p[0]
rows = []
for s in range(1, 110):
    for r in ("R01", "R02"):
        f = os.path.join(data, "S%03d" % s, "S%03d%s.edf" % (s, r))
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        raw = mne.io.read_raw_edf(f, preload=True); x = raw.get_data()
        zero_frac = (x == 0).mean(axis=1)
        rows.append({"file": os.path.basename(f), "subject": "S%03d" % s, "run": r, "sfreq": raw.info["sfreq"],
                     "n_samples": int(x.shape[1]), "seconds": x.shape[1] / raw.info["sfreq"], "n_channels": int(x.shape[0]),
                     "windows_1s": int((x.shape[1] - 160) // 160 + 1), "max_zero_fraction": float(zero_frac.max()),
                     "channels_mostly_zero": int((zero_frac > 0.5).sum()), "flat_channels": int((x.std(axis=1) == 0).sum()),
                     "max_abs_uV": float(np.abs(x).max() * 1e6), "sha256": h,
                     "physionet_sha256_match": (ref.get(os.path.basename(f)) == h) if ref else None})
summary = {"files": len(rows), "sfreq_values": sorted({r["sfreq"] for r in rows}),
           "files_not_160Hz": [r["file"] for r in rows if r["sfreq"] != 160],
           "short_files": [(r["file"], r["n_samples"]) for r in rows if r["windows_1s"] != 61],
           "total_windows_1s": sum(r["windows_1s"] for r in rows),
           "files_with_zero_runs": [(r["file"], round(r["max_zero_fraction"], 4)) for r in rows if r["max_zero_fraction"] > 0.01],
           "files_with_flat_channels": [r["file"] for r in rows if r["flat_channels"]],
           "physionet_list_loaded": bool(ref), "physionet_matches": sum(1 for r in rows if r["physionet_sha256_match"]),
           "physionet_mismatches": [r["file"] for r in rows if r["physionet_sha256_match"] is False]}
json.dump({"summary": summary, "files": rows}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
