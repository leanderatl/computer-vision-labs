"""
LAB 08 - Haar Cascade Experimental Analysis

Computer Vision Labs

Object detection using pretrained cascade classifiers.
No model training or fine-tuning is performed.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def load_image(path):

    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to decode image.")

    return image


def load_classifier(path):

    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    original_directory = Path.cwd()

    with tempfile.TemporaryDirectory(
        prefix="haar_"
    ) as temp:

        temporary_xml = Path(temp) / "cascade.xml"

        shutil.copyfile(path, temporary_xml)

        try:
            os.chdir(temp)

            classifier = cv2.CascadeClassifier(
                "cascade.xml"
            )

            if classifier.empty():
                raise ValueError("Invalid classifier.")

        finally:
            os.chdir(original_directory)

    return classifier


def preprocess(image, method):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    if method == "equalize":
        return cv2.equalizeHist(gray)

    if method == "clahe":

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        return clahe.apply(gray)

    return gray


def main():

    parser = argparse.ArgumentParser(
        description="Haar Cascade experimental detection"
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--cascade", required=True)

    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.10
    )

    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=3
    )

    parser.add_argument(
        "--min-width",
        type=int,
        default=30
    )

    parser.add_argument(
        "--min-height",
        type=int,
        default=30
    )

    parser.add_argument(
        "--preprocess",
        choices=["gray", "equalize", "clahe"],
        default="gray"
    )

    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--show",
        action="store_true"
    )

    args = parser.parse_args()

    if args.scale_factor <= 1:
        parser.error("Scale factor must be greater than 1.")

    if args.min_neighbors < 0:
        parser.error("Min neighbors cannot be negative.")

    if min(args.min_width, args.min_height) <= 0:
        parser.error("Minimum dimensions must be positive.")

    image = load_image(args.image)
    classifier = load_classifier(args.cascade)

    start_pre = time.perf_counter()

    processed = preprocess(
        image,
        args.preprocess
    )

    preprocessing_ms = (
        time.perf_counter() - start_pre
    ) * 1000

    start = time.perf_counter()

    detections = classifier.detectMultiScale(
        processed,
        scaleFactor=args.scale_factor,
        minNeighbors=args.min_neighbors,
        minSize=(
            args.min_width,
            args.min_height
        )
    )

    detection_ms = (
        time.perf_counter() - start
    ) * 1000

    result = image.copy()
    boxes = []

    for index, box in enumerate(
        detections,
        start=1
    ):

        x, y, w, h = map(int, box)

        boxes.append({
            "id": index,
            "x": x,
            "y": y,
            "width": w,
            "height": h
        })

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            str(index),
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    height, width = image.shape[:2]

    report = {
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "image": Path(args.image).name,
        "classifier": Path(args.cascade).name,
        "resolution": [width, height],
        "scale_factor": args.scale_factor,
        "min_neighbors": args.min_neighbors,
        "min_size": [
            args.min_width,
            args.min_height
        ],
        "preprocessing": args.preprocess,
        "detections": len(boxes),
        "preprocessing_ms": round(
            preprocessing_ms, 2
        ),
        "detection_ms": round(
            detection_ms, 2
        ),
        "combined_ms": round(
            preprocessing_ms + detection_ms, 2
        ),
        "bounding_boxes": boxes,
        "validation": "pending_visual_review"
    }

    output = Path(args.output).resolve()

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    image_output = output / "detection.png"
    report_output = output / "metrics.json"

    if image_output.exists() or report_output.exists():
        raise FileExistsError(
            "Output already exists. Use a new directory."
        )

    success, encoded = cv2.imencode(
        ".png",
        result
    )

    if not success:
        raise RuntimeError("Image encoding failed.")

    encoded.tofile(str(image_output))

    report_output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))

    print("\nProcessing completed.")
    print("Visual validation is still required.")

    if args.show:

        factor = min(
            1200 / width,
            750 / height,
            1.0
        )

        display = cv2.resize(
            result,
            (
                max(1, int(width * factor)),
                max(1, int(height * factor))
            ),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            "Haar Cascade - Detection",
            display
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()