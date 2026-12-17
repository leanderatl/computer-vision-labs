# LAB 09 - Comparative Analysis of Face Detection Algorithms

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13.0-5C3EE8?logo=opencv&logoColor=white)
![Dlib](https://img.shields.io/badge/Dlib-20.0.1-blue)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-013243?logo=numpy&logoColor=white)
![Conda](https://img.shields.io/badge/Conda-Miniforge-44A833?logo=anaconda&logoColor=white)
![Haar](https://img.shields.io/badge/Algorithm-Haar%20Cascade-blue)
![HOG](https://img.shields.io/badge/Algorithm-HOG%20%2B%20SVM-orange)
![CNN](https://img.shields.io/badge/Deep%20Learning-CNN%20%2B%20MMOD-red)
![CPU](https://img.shields.io/badge/Inference-CPU-lightgrey)
![Status](https://img.shields.io/badge/Status-Experimental-success)

## 1. Overview

This laboratory investigates three approaches to facial detection:

- Haar Cascade: classical computer vision.
- HOG + SVM: handcrafted features and machine learning.
- CNN + MMOD: deep learning-based object detection.

The study evaluates detection performance, computational cost,
parameter sensitivity, image preprocessing and reproducibility.

All models are pretrained. No model training or fine-tuning
was performed.

## 2. Research Objectives

- Compare three facial detection approaches.
- Investigate the detection of small faces.
- Evaluate inference latency on CPU hardware.
- Explore region-of-interest optimization.
- Apply bicubic interpolation and contrast enhancement.
- Preserve experimental evidence and methodological limitations.

## 3. Computational Environment

| Component | Specification |
|---|---|
| Operating system | Windows 10 Pro 64-bit |
| Processor | Intel Core i5-4590S |
| CPU cores / threads | 4 / 4 |
| RAM | 15.95 GB |
| Python | 3.12.16 |
| OpenCV | 4.13.0 |
| Dlib | 20.0.1 |
| NumPy | 2.2.6 |
| CUDA | Disabled |
| Environment manager | Miniforge / Conda |

## 4. Experimental Methodology

The laboratory follows the DRS/NDRS validation protocol:

- DRS: expected result achieved.
- NDRS: expected result not achieved.
- Technical DRS: successful execution.
- Experimental DRS: experimental objective achieved.
- Experimental NDRS: execution succeeded without the expected detection improvement.

Negative results are retained as experimental evidence.

## 5. Algorithms

| Algorithm | Feature representation | Detection approach |
|---|---|---|
| Haar Cascade | Haar-like features | Boosted classifier cascade |
| HOG + SVM | Gradient orientation histograms | Support vector machine |
| CNN + MMOD | Learned convolutional features | Neural network with MMOD loss |

## 6. Comparative Experiment

Input image: people3.jpg.

Original resolution: 626 x 294 pixels.

Nine visible faces were identified through visual inspection.

### 6.1 Baseline

| Algorithm | Parameters | Detections | Latency |
|---|---|---:|---:|
| Haar Cascade | SF=1.10, MN=3, MS=30x30 | 0 | 33.59 ms |
| HOG | Upsample=0, Threshold=0 | 0 | 33.35 ms |
| CNN | Upsample=0 | 0 | 5824.08 ms |

Result: technical DRS, experimental NDRS.

### 6.2 Parameter Adjustment

| Algorithm | Parameters | Detections | Latency |
|---|---|---:|---:|
| Haar Cascade | SF=1.05, MN=3, MS=15x15 | 0 | 91.42 ms |
| HOG | Upsample=2, Threshold=0 | 0 | 520.66 ms |
| CNN | Upsample=2 | 0 | 82015.82 ms |

Increasing computational cost did not improve detection
in these configurations.

Result: experimental NDRS.

### 6.3 ROI and Bicubic Interpolation

A manually selected horizontal ROI was extracted from
the original image.

| Parameter | Value |
|---|---|
| ROI coordinates | x=[0,626), y=[65,125) |
| ROI resolution | 626 x 60 |
| Enlargement factor | 4x |
| Interpolation | INTER_CUBIC |
| Processed resolution | 2504 x 240 |
| CLAHE clip limit | 2.0 |
| CLAHE tile grid | 8 x 8 |
| Haar scale factor | 1.05 |
| Haar min neighbors | 3 |
| Haar min size | 24 x 24 |
| HOG upsample | 0 |
| HOG threshold | 0.0 |
| CNN upsample | 0 |

CLAHE was applied exclusively to the Haar grayscale input.

### 6.4 Final Detection Results

| Metric | Haar Cascade | HOG | CNN |
|---|---:|---:|---:|
| Detections | 9 | 0 | 0 |
| True positives | 9 | 0 | 0 |
| False positives | 0 | 0 | 0 |
| False negatives | 0 | 9 | 9 |
| Precision | 100% | Undefined | Undefined |
| Recall | 100% | 0% | 0% |
| F1-score | 100% | 0% | 0% |
| Inference latency | 210.89 ms | 106.43 ms | 21641.11 ms |
| Theoretical FPS | 4.7419 | 9.3958 | 0.0462 |
| Experimental status | DRS | NDRS | NDRS |

Detection metrics are based on visual correspondence,
not independently annotated ground-truth bounding boxes.

## 7. Processing Architecture

    Original image
          |
          v
    Manual ROI extraction
          |
          v
    Bicubic interpolation (4x)
          |
          +----------------------+----------------------+
          |                      |                      |
          v                      v                      v
    Grayscale + CLAHE       RGB conversion        RGB conversion
          |                      |                      |
          v                      v                      v
    Haar Cascade             HOG + SVM              CNN + MMOD
          |                      |                      |
          +----------------------+----------------------+
                                 |
                                 v
                    Global coordinate mapping
                                 |
                                 v
                    Comparative visualization
                                 |
                                 v
                       Experimental report

## 8. Supporting Performance Benchmarks

Independent benchmark sessions were conducted before
the comparative experiment.

### 8.1 HOG Benchmark

Image: gabriel.png (400 x 300).

- Warm-up iterations: 10.
- Measured iterations: 100.
- Upsample: 0.
- Threshold: 0.0.

### 8.2 CNN Benchmarks

Two configurations were evaluated:

- Full frame: gabriel.png, 400 x 300, upsample=0.
- ROI: megan.jpg, 80 x 80, upsample=1.

Each configuration used five warm-up iterations and
30 measured iterations.

### 8.3 Statistical Results

| Metric | HOG Full Frame | CNN Full Frame | CNN ROI |
|---|---:|---:|---:|
| Iterations | 100 | 30 | 30 |
| Mean latency (ms) | 22.35 | 3322.58 | 730.38 |
| Median (ms) | 21.50 | 3318.75 | 727.56 |
| Sample standard deviation (ms) | 3.09 | 51.91 | 11.92 |
| Coefficient of variation | 13.83% | 1.56% | 1.63% |
| P90 (ms) | 26.10 | 3381.28 | 746.94 |
| P95 (ms) | 29.40 | 3409.13 | 749.07 |
| P99 (ms) | 34.30 | 3453.17 | 758.11 |
| Theoretical FPS | 44.74 | 0.3010 | 1.3692 |
| Detection repeatability | 100% | 100% | 100% |
| Iterations within 30 FPS budget | 98/100 | 0/30 | 0/30 |

Total measured benchmark iterations: 160.

On gabriel.png, CNN mean inference latency was approximately
148.66 times higher than HOG mean inference latency.

Repeatability does not represent general detection accuracy.

## 9. CNN Region-of-Interest Optimization

Image: megan.jpg (600 x 337).

| Configuration | Detections | Latency |
|---|---:|---:|
| Full frame, upsample=0 | 0 | 6838.43 ms |
| Full frame, upsample=1 | 1 | 20610.58 ms |
| ROI 140x110, upsample=1 | 1 | 2006.87 ms |
| ROI 140x110, upsample=0 | 0 | 458.36 ms |
| ROI 80x80, upsample=1 | 1 | 955.09 ms |

Comparing full frame and ROI 80x80 at upsample=1:

- Observed latency reduction: 95.37%.
- Input pixel reduction: 96.83%.
- Observed speedup: 21.58x.
- IoU between predicted bounding boxes: 1.0000.

The IoU measures agreement between predictions,
not agreement with annotated ground truth.

## 10. Experimental Evidence

| File | Description |
|---|---|
| [hog_benchmark.csv](experiments/hog_benchmark.csv) | 100 HOG benchmark records |
| [hog_report.json](experiments/hog_report.json) | HOG experimental report |
| [cnn_benchmark.csv](experiments/cnn_benchmark.csv) | 60 CNN benchmark records |
| [cnn_report.json](experiments/cnn_report.json) | CNN experimental report |
| [comparison_baseline.json](experiments/comparison_baseline.json) | Baseline comparison |
| [comparison_adjusted.json](experiments/comparison_adjusted.json) | Parameter adjustment |
| [comparison_roi.json](experiments/comparison_roi.json) | ROI experiment |
| [SHA256SUMS.txt](experiments/SHA256SUMS.txt) | Evidence integrity manifest |

Original evidence files were preserved without modification.

The comparative JSON files retain their original visual
validation status. The subsequent visual assessment
is documented in this README.

## 11. Reproduction

### Environment

From the LAB 09 directory:

    conda env create -f environment.yml
    conda activate cv-dlib

The environment specification targets the tested Windows
CPU configuration. It is not a complete dependency lockfile.

### Required external assets

- people3.jpg
- haarcascade_frontalface_default.xml
- mmod_human_face_detector.dat

Course images and pretrained model files are not distributed
with this laboratory.

Obtain the required assets from authorized sources.

### Baseline

    python scripts/face_detection_comparison.py --image "PATH/people3.jpg" --haar "PATH/haarcascade_frontalface_default.xml" --cnn "PATH/mmod_human_face_detector.dat" --mode baseline --output results/baseline

### Adjusted Parameters

    python scripts/face_detection_comparison.py --image "PATH/people3.jpg" --haar "PATH/haarcascade_frontalface_default.xml" --cnn "PATH/mmod_human_face_detector.dat" --mode adjusted --output results/adjusted

### ROI Experiment

    python scripts/face_detection_comparison.py --image "PATH/people3.jpg" --haar "PATH/haarcascade_frontalface_default.xml" --cnn "PATH/mmod_human_face_detector.dat" --mode roi --output results/roi

The script generates a comparative PNG panel and a JSON report.

Existing output files are protected against overwriting.

The consolidated script has passed syntax and CLI validation.
Full inference equivalence has not yet been independently tested.

## 12. Scientific Limitations

- The main comparative experiment uses a single image.
- The ROI was manually selected using prior image knowledge.
- Detection metrics rely on visual inspection.
- No independent annotated validation dataset was used.
- CLAHE was applied only to the Haar input.
- Multiple parameters were changed simultaneously.
- Comparative latency values are individual measurements.
- Benchmark sessions use different iteration counts.
- CNN benchmark configurations use different images.
- Theoretical FPS excludes the complete processing pipeline.
- Model confidence scores are not calibrated probabilities.
- The supporting benchmark CSV files were generated by
  earlier experimental scripts, not the consolidated CLI.
- Results cannot establish universal algorithm superiority.

## 13. Conclusion

The experiments demonstrate the importance of image
preprocessing and computational constraints in computer vision.

Haar Cascade recovered all nine visually identified faces
in the selected comparative image after ROI extraction,
bicubic interpolation and contrast enhancement.

HOG demonstrated substantially lower inference latency
than CNN in the supporting frontal-face benchmark.

CNN successfully detected a challenging face in a separate
experiment where HOG failed under the tested configurations.

The results support application-specific algorithm selection
rather than assuming that architectural complexity guarantees
better detection performance.

## 14. Learning Outcomes

- Classical computer vision.
- Handcrafted feature extraction.
- Convolutional neural network inference.
- Image preprocessing and contrast enhancement.
- Spatial coordinate transformation.
- ROI-based computational optimization.
- Statistical performance analysis.
- Experimental reproducibility.
- SHA-256 evidence integrity.
- Technical and scientific documentation.

## 15. References

- Viola, P.; Jones, M. Rapid Object Detection using a
  Boosted Cascade of Simple Features. CVPR, 2001.
- Dalal, N.; Triggs, B. Histograms of Oriented Gradients
  for Human Detection. CVPR, 2005.
- King, D. E. Max-Margin Object Detection. 2015.
- OpenCV documentation: https://docs.opencv.org/
- Dlib documentation: https://dlib.net/

## Author

**Leandro Carneiro**

Artificial Intelligence, Machine Learning and Computer Vision.

Human Imagination Studio.

Part of the Computer Vision Labs research portfolio.

**Status: Experimental study completed.**