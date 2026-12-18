# Subject-wise evaluation of EEG eye-state classifiers (PhysioNet EEGMMIDB)

Code, analysis plan and result files for the manuscript "A partition audit for windowed EEG classifiers: shared-sample counts, subject mixing and window overlap, with eye state as a test case" (F. Effendy, I. Werdiningsih, Taufik, B. Nuqoba, Universitas Airlangga).

## Data

Baseline runs R01 (eyes open, label 0) and R02 (eyes closed, label 1) of S001 to S109 from the PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 (https://physionet.org/content/eegmmidb/1.0.0/), read from the Hugging Face mirror `raei/Schalk-2009-EEGMotorMovementImagery` at revision `d9c07d0d851e84e2818703e27b4df9ffcece63e2`. No EEG data are stored here. `results/main/SHA256SUMS.txt` lists the SHA-256 of all 218 files; `results/data_check.json` shows that every hash matches the checksum list published by PhysioNet.

## Layout

| Path | Content |
|---|---|
| `plan/` | Analysis plan fixed before the experiment (hash 7acd043a24fb9c76) |
| `code/run_experiment.py` | Main experiment: partitions A to D, seven models, seeds 42, 52, 62 |
| `code/analyze.py` | Statistics, tables and Figures 2 to 5 from the result files (manuscript Fig. 2 = `fig2_partition_inflation`, Fig. 3 = `fig3_per_subject`, Fig. 4 = `fig5_paired_differences`, Fig. 5 = `fig4_confusion`) |
| `code/fig1_protocol.py` | Figure 1 (black and white, drawn at the printed width of 160 mm with 7.5-pt text) |
| `code/exposure.py` | Audit step 2 from the window identifiers alone: rebuilds the folds of A to D, B' and D' from the recording lengths in `results/data_check.json`, checks them against the stored shared-window counts, and gives the mean share of test-window samples inside training windows (`results/main/exposure.json`; Table 1 and Section 3.7) |
| `code/partition_tests.py` | Exploratory, added after the plan: per-subject bootstrap intervals for the differences between partitions (`results/main/partition_tests.json`) |
| `code/eegnet_tests.py` | Exploratory, added after the plan: EEGNet against Random Forest and SVM under partition A with the same three tests as the primary comparison (`results/main/eegnet_tests.json`) |
| `code/supplement_tests.py` | Exploratory, added after the plan: Table S1 (the 20 tests between partitions with Holm correction), the direct test of the change in the 1D-CNN-BiLSTM minus EEGNet difference from A to D, and the same contrasts for each seed alone (`results/main/supplement_tests.json`, `results/main/table_S1.csv`) |
| `code/revision_runs.py` | Exploratory, added after the plan: partitions B and D with the overlapping windows thinned to the size of the non-overlapping set, and a 1D-CNN without the BiLSTM under A and D (`workflows/eeg-revision.yml`) |
| `code/revision_tests.py` | Tests on the output of `revision_runs.py` |
| `code/data_check.py` | Header, length, zero and checksum check of the 218 files |
| `code/sensitivity.py` | Additional analyses (filtering, channel subsets, window length, time blocks, Riemannian baseline) |
| `environment/` | Pinned package lists (Python 3.12, CPU) |
| `workflows/` | The job definitions used to run the code (Docker `python:3.12-slim`) |
| `results/main/` | Per-run JSON results, logs and `numbers.json` (numbers of Tables I to IV) |
| `results/sensitivity/` | Additional analyses of Table V (seed 42; Riemannian baseline three seeds) |

## Reproduce

```
pip install -r environment/requirements_main.txt
python code/run_experiment.py DATA_DIR results/main
python code/analyze.py results/main OUT_DIR
```

`DATA_DIR` holds `S001/S001R01.edf` and so on. The full run took about 10 h on 28 CPU cores.

## License

Code under the MIT License (see `LICENSE`). The EEG data remain under the PhysioNet license (ODC-By 1.0).
