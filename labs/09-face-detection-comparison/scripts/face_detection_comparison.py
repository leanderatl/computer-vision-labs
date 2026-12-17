"""Comparative face detection experiments using Haar, HOG and CNN."""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import dlib
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comparative face detection laboratory."
    )

    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--haar", required=True, type=Path)
    parser.add_argument("--cnn", required=True, type=Path)

    parser.add_argument(
        "--mode",
        choices=["baseline", "adjusted", "roi"],
        default="baseline"
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    return parser.parse_args()


def load_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError("Unable to decode image.")

    return image


def load_detectors(haar_path, cnn_path):

    haar_path = haar_path.resolve()
    cnn_path = cnn_path.resolve()

    with tempfile.TemporaryDirectory(
        prefix="face_comparison_"
    ) as temp:

        directory = Path(temp)

        shutil.copyfile(
            haar_path,
            directory / "haar.xml"
        )

        shutil.copyfile(
            cnn_path,
            directory / "cnn.dat"
        )

        original_directory = Path.cwd()

        try:
            os.chdir(directory)

            haar = cv2.CascadeClassifier("haar.xml")

            if haar.empty():
                raise RuntimeError("Invalid Haar model.")

            hog = dlib.get_frontal_face_detector()

            cnn = dlib.cnn_face_detection_model_v1(
                "cnn.dat"
            )

        finally:
            os.chdir(original_directory)

    return haar, hog, cnn


def prepare_image(image, mode):

    height, width = image.shape[:2]

    roi = (0, 0, width, height)
    scale = 1

    if mode == "baseline":

        parameters = {
            "scale_factor": 1.10,
            "min_neighbors": 3,
            "min_size": (30, 30),
            "upsample": 0,
            "clahe": False
        }

    elif mode == "adjusted":

        parameters = {
            "scale_factor": 1.05,
            "min_neighbors": 3,
            "min_size": (15, 15),
            "upsample": 2,
            "clahe": False
        }

    else:

        if (width, height) != (626, 294):
            raise ValueError(
                "The manual ROI requires the original "
                "626x294 experimental image."
            )

        roi = (0, 65, width, 125)
        scale = 4

        parameters = {
            "scale_factor": 1.05,
            "min_neighbors": 3,
            "min_size": (24, 24),
            "upsample": 0,
            "clahe": True
        }

    x1, y1, x2, y2 = roi

    processed = image[y1:y2, x1:x2].copy()

    if scale != 1:

        processed = cv2.resize(
            processed,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    gray = cv2.cvtColor(
        processed,
        cv2.COLOR_BGR2GRAY
    )

    if parameters["clahe"]:

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        gray = clahe.apply(gray)

    rgb = np.ascontiguousarray(
        cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    )

    return gray, rgb, roi, scale, parameters


def global_box(box, roi, scale):

    a, b, c, d = box
    x1, y1, x2, y2 = roi

    result = (
        max(x1, x1 + int(np.floor(a / scale))),
        max(y1, y1 + int(np.floor(b / scale))),
        min(x2 - 1, x1 + int(np.ceil((c + 1) / scale)) - 1),
        min(y2 - 1, y1 + int(np.ceil((d + 1) / scale)) - 1)
    )

    if result[2] < result[0] or result[3] < result[1]:
        return None

    return result


def save_png(path, image):

    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError("PNG encoding failed.")

    with path.open("xb") as file:
        file.write(buffer.tobytes())


def main():

    args = parse_args()

    image = load_image(args.image)
    height, width = image.shape[:2]

    args.output.mkdir(parents=True, exist_ok=True)

    panel_path = args.output / f"{args.mode}_comparison.png"
    report_path = args.output / f"{args.mode}_results.json"

    if panel_path.exists() or report_path.exists():
        raise FileExistsError(
            "Output already exists. Choose another directory."
        )

    start = time.perf_counter()

    gray, rgb, roi, scale, params = prepare_image(
        image, args.mode
    )

    preprocessing_ms = (
        time.perf_counter() - start
    ) * 1000

    haar, hog, cnn = load_detectors(
        args.haar, args.cnn
    )

    results = []
    panels = []

    def register(name, detections, latency, color):

        canvas = image.copy()
        boxes = []

        if args.mode == "roi":

            x1, y1, x2, y2 = roi

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (255, 255, 0),
                1
            )

        for box, score in detections:

            mapped = global_box(box, roi, scale)

            if mapped is None:
                continue

            boxes.append({
                "box": mapped,
                "score": score
            })

            x1, y1, x2, y2 = mapped

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                color,
                1
            )

        panel = cv2.copyMakeBorder(
            canvas,
            45, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(35, 35, 35)
        )

        label = (
            f"{name} | Faces: {len(boxes)} | "
            f"{latency:.2f} ms"
        )

        cv2.putText(
            panel,
            label,
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        panels.append(panel)

        results.append({
            "algorithm": name,
            "detections": len(boxes),
            "boxes": boxes,
            "latency_ms": latency,
            "theoretical_fps": 1000 / latency
        })

        print(label, flush=True)

    print("Running Haar Cascade...", flush=True)

    start = time.perf_counter()

    faces = haar.detectMultiScale(
        gray,
        scaleFactor=params["scale_factor"],
        minNeighbors=params["min_neighbors"],
        minSize=params["min_size"]
    )

    elapsed = (time.perf_counter() - start) * 1000

    register(
        "HAAR",
        [
            ((x, y, x + w - 1, y + h - 1), None)
            for x, y, w, h in faces
        ],
        elapsed,
        (0, 255, 0)
    )

    print("Running HOG...", flush=True)

    start = time.perf_counter()

    faces, scores, _ = hog.run(
        rgb,
        params["upsample"],
        0.0
    )

    elapsed = (time.perf_counter() - start) * 1000

    register(
        "HOG",
        [
            (
                (r.left(), r.top(), r.right(), r.bottom()),
                float(score)
            )
            for r, score in zip(faces, scores)
        ],
        elapsed,
        (255, 255, 0)
    )

    print("Running CNN MMOD...", flush=True)

    start = time.perf_counter()

    faces = cnn(rgb, params["upsample"])

    elapsed = (time.perf_counter() - start) * 1000

    register(
        "CNN",
        [
            (
                (
                    f.rect.left(),
                    f.rect.top(),
                    f.rect.right(),
                    f.rect.bottom()
                ),
                float(f.confidence)
            )
            for f in faces
        ],
        elapsed,
        (0, 165, 255)
    )

    save_png(panel_path, np.vstack(panels))

    report = {
        "image": args.image.name,
        "original_resolution": [width, height],
        "processed_resolution": [
            rgb.shape[1], rgb.shape[0]
        ],
        "mode": args.mode,
        "roi": roi,
        "scale": scale,
        "parameters": params,
        "hog_threshold": 0.0,
        "preprocessing_ms": preprocessing_ms,
        "cuda": bool(dlib.DLIB_USE_CUDA),
        "versions": {
            "opencv": cv2.__version__,
            "dlib": dlib.__version__,
            "numpy": np.__version__
        },
        "results": results,
        "visual_validation": "PENDING"
    }

    with report_path.open("x", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("Panel:", panel_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()