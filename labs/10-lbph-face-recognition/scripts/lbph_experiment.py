"""LBPH training and closed-set evaluation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_partition(root, records):
    images = []
    labels = []
    hashes = set()

    for record in records:
        path = (root / record["output"]).resolve()

        if not path.is_relative_to(root.resolve()):
            raise ValueError("Image outside dataset directory")

        digest = sha256(path)

        if digest != record["sha256"]:
            raise ValueError("Image integrity failure")

        if digest in hashes:
            raise ValueError("Duplicate image")

        hashes.add(digest)

        image = cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or image.shape != (160, 160):
            raise ValueError("Invalid image")

        images.append(image)
        labels.append(int(record["subject"]))

    return images, np.asarray(labels, dtype=np.int32), hashes


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--grid", type=int, default=8)

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError("Output directory already exists")

    if not hasattr(cv2, "face"):
        raise RuntimeError("OpenCV face module unavailable")

    if args.radius not in (1, 2, 3):
        raise ValueError("Unsupported radius")

    if args.neighbors not in (8, 10):
        raise ValueError("Unsupported neighbors")

    if args.grid not in (4, 8, 12):
        raise ValueError("Unsupported grid")

    train_records = read_manifest(args.train)
    test_records = read_manifest(args.test)

    train, y_train, train_hashes = load_partition(
        args.images, train_records
    )

    test, y_test, test_hashes = load_partition(
        args.images, test_records
    )

    if not train or not test:
        raise ValueError("Empty partition")

    if train_hashes & test_hashes:
        raise ValueError("Training/test leakage")

    if not set(y_test).issubset(set(y_train)):
        raise ValueError("Unknown test class")

    model = cv2.face.LBPHFaceRecognizer_create(
        radius=args.radius,
        neighbors=args.neighbors,
        grid_x=args.grid,
        grid_y=args.grid
    )

    start = perf_counter()
    model.train(train, y_train)
    training_ms = (perf_counter() - start) * 1000

    predictions = []
    latencies = []

    for image in test:
        start = perf_counter()
        predicted, distance = model.predict(image)
        latencies.append((perf_counter() - start) * 1000)
        predictions.append(predicted)

    predicted = np.asarray(predictions)

    classes = sorted(set(y_train.tolist()))
    index = {label: i for i, label in enumerate(classes)}

    matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int32
    )

    for actual, prediction in zip(y_test, predicted):
        matrix[index[actual], index[prediction]] += 1

    scores = []

    for i in range(len(classes)):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum()) - tp
        fn = int(matrix[i, :].sum()) - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0

        scores.append((precision, recall, f1))

    scores = np.asarray(scores)

    report = {
        "algorithm": "LBPH",
        "radius": args.radius,
        "neighbors": args.neighbors,
        "grid": args.grid,
        "training_samples": len(train),
        "test_samples": len(test),
        "correct": int(np.sum(y_test == predicted)),
        "accuracy": float(np.mean(y_test == predicted)),
        "macro_precision": float(scores[:, 0].mean()),
        "macro_recall": float(scores[:, 1].mean()),
        "macro_f1": float(scores[:, 2].mean()),
        "training_ms": training_ms,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95))
    }

    args.output.mkdir(parents=True)

    with (args.output / "report.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    with (args.output / "confusion_matrix.csv").open(
        "x", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["expected"] + classes)

        for label, row in zip(classes, matrix):
            writer.writerow([label] + row.tolist())

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()