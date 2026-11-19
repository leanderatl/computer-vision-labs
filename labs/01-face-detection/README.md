# Lab 01 — Face Detection with Haar Cascade

## Overview

This laboratory demonstrates face detection in a static image using OpenCV and a pretrained Haar Cascade classifier.

The experiment focuses on classical computer vision techniques without deep learning or webcam input.

## Technologies

- Python
- OpenCV
- Haar Cascade Classifier

## Processing Pipeline

1. Load the input image.
2. Convert the image from BGR to grayscale.
3. Load the pretrained frontal-face Haar Cascade classifier.
4. Detect faces using `detectMultiScale()`.
5. Draw green bounding boxes around detected faces.
6. Save the processed image.

## Detection Parameters

| Parameter | Value |
|---|---|
| scaleFactor | 1.1 |
| minNeighbors | 5 |
| minSize | (30, 30) |

These parameters can be adjusted to study their impact on detection results.

## Files

- `face_detection.py` — Face detection implementation.
- `images/people1.jpg` — Original input image.
- `images/resultado_faces_lab01.jpg` — Generated detection result.

## Execution

From the repository root:

```powershell
py -3.6 labs/01-face-detection/face_detection.py
```

The script saves the processed image in the `images` directory.

## Validation

Status: DRS — Expected result achieved.

The algorithm was executed successfully and the resulting image was visually inspected.

## Notes

Haar Cascade is a classical object detection approach. It may produce false positives or miss faces depending on lighting, orientation, scale, and image quality.

This laboratory is part of the Human Imagination Studio Computer Vision Labs portfolio.
