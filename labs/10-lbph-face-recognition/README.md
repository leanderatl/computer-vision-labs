# LAB 10 - LBPH Face Recognition

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-blue)
![Algorithm](https://img.shields.io/badge/Algorithm-LBPH-orange)
![Conda](https://img.shields.io/badge/Environment-Conda-green)
![Accuracy](https://img.shields.io/badge/Accuracy-95.56%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Experimental-blue)

## 1. Objective

Develop and evaluate a supervised facial recognition
pipeline using Local Binary Patterns Histograms (LBPH),
OpenCV and statistical validation.

This laboratory investigates the trade-off between
recognition performance and computational complexity.

## 2. Dataset

Yale Face Database.

- Original images: 165
- Unique images: 156
- Redundant samples: 9
- Classes: 15
- Development samples: 111
- Test samples: 45
- Test samples per class: 3
- Standardized resolution: 160 x 160
- Random seed: 42

Exact duplicates were identified using SHA-256.
No original images were physically deleted.

No exact duplicate overlap was detected between
the development and test partitions.

## 3. Experimental methodology

1. Dataset inventory.
2. Facial detection and preprocessing.
3. Visual validation.
4. Duplicate auditing.
5. Stratified development/test partition.
6. Baseline LBPH training.
7. Baseline recognition.
8. Statistical evaluation.
9. Stratified three-fold grid search.
10. Optimized model training.
11. Paired test comparison.
12. Evidence auditing.

## 4. Hyperparameters

| Parameter | Baseline | Optimized |
|---|---:|---:|
| Radius | 1 | 3 |
| Neighbors | 8 | 10 |
| Grid X | 8 | 12 |
| Grid Y | 8 | 12 |
| Histogram dimensions | 16384 | 147456 |

Descriptor dimensionality:

    D = 2^neighbors * grid_x * grid_y

## 5. Cross-validation

The hyperparameter search used only the 111
development samples.

- Configurations: 18
- Folds: 3
- Training runs: 54
- Validation predictions: 1998
- Selection metric: mean macro F1

| Metric | Baseline | Optimized |
|---|---:|---:|
| Accuracy | 78.38% | 83.78% |
| Macro F1 | 76.34% | 82.68% |

Macro F1 improvement: 6.34 percentage points.

## 6. Final test results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Accuracy | 88.89% | 95.56% |
| Macro Precision | 92.33% | 96.67% |
| Macro Recall | 88.89% | 95.56% |
| Macro F1 | 88.81% | 95.43% |
| Macro Specificity | 99.21% | 99.68% |
| Correct predictions | 40 | 43 |
| Incorrect predictions | 5 | 2 |

Accuracy improvement: 6.67 percentage points.

Macro F1 improvement: 6.62 percentage points.

Observed error reduction: 60%.

## 7. Paired comparison

| Outcome | Samples |
|---|---:|
| Correct in both models | 40 |
| Corrected errors | 3 |
| New errors | 0 |
| Persistent errors | 2 |

Exact two-sided McNemar test: p = 0.25.

The observed improvement is not statistically
significant at the 5% significance level.

## 8. Computational performance

| Metric | Baseline | Optimized |
|---|---:|---:|
| Training time | 1946.17 ms | 523.97 ms |
| Mean inference latency | 9.26 ms | 28.22 ms |
| Median inference latency | 5.53 ms | 26.51 ms |
| P95 inference latency | 9.74 ms | 31.14 ms |
| Theoretical FPS | 107.94 | 35.43 |
| Model size | 14.02 MiB | 85.50 MiB |

Execution environment:

- Windows 10
- Intel Core i5-4590S
- 16 GB RAM
- CPU inference
- Python 3.12.16
- OpenCV 4.13.0
- NumPy 2.2.6

Training times are individual observations,
not repeated benchmark estimates.

Theoretical FPS excludes image acquisition,
face detection and preprocessing.

## 9. Reproduction

Create the Conda environment:

    conda env create -f environment.yml
    conda activate lab10-lbph

Run the baseline experiment:

    python scripts/lbph_experiment.py --images PATH --train TRAIN_CSV --test TEST_CSV --output baseline_run

Run the optimized experiment:

    python scripts/lbph_experiment.py --images PATH --train TRAIN_CSV --test TEST_CSV --output optimized_run --radius 3 --neighbors 10 --grid 12

The script expects locally prepared grayscale
face images with a resolution of 160 x 160.

The training and test CSV manifests must contain
the columns output, subject and sha256.

The supplied script reproduces training and
evaluation using prepared partitions. It does
not reproduce the entire preprocessing and
grid search pipeline.

## 10. Experimental limitations

- Small dataset with 15 enrolled identities.
- Closed-set recognition only.
- No unknown-person rejection evaluation.
- No presentation attack or liveness evaluation.
- Exact hash matching does not detect all near duplicates.
- Test results were previously observed for the baseline.
- Hyperparameters were selected using development data.
- No independent external validation dataset.
- Results cannot establish production biometric security.

## 11. Privacy and data governance

Original photographs, facial descriptors,
individual prediction records and trained
biometric models are not redistributed.

Only source code and aggregate experimental
evidence are included.

## 12. Validation protocol

DRS: Expected Result Achieved.
NDRS: Expected Result Not Achieved.

- Dataset preparation: DRS
- Duplicate auditing: DRS
- Baseline training: DRS
- Statistical evaluation: DRS
- Grid search: DRS
- Optimized evaluation: DRS

## 13. References

- Yale Face Database.
- OpenCV Face Recognition documentation.
- Local Binary Patterns Histograms (LBPH).

## Author

Leandro Carneiro

Computer Vision and Machine Learning Research