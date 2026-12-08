"""Lightweight source-shift guzheng technique benchmark.

The public Arrow files contain JPEG renderings of Mel, CQT, and chroma features.
This baseline deliberately uses a small linear model so the comparison emphasizes
representation and domain shift rather than compute scale.
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tmp" / "research-data" / "guzheng"
RESULTS = Path(__file__).with_name("results.json")
CACHE = DATA / "features.npz"
LABELS = [
    "vibrato",
    "upward_portamento",
    "downward_portamento",
    "returning_portamento",
    "glissando",
    "tremolo",
    "harmonics",
    "plucks",
]
REPRESENTATIONS = ("mel", "cqt", "chroma")
SEED = 2027


def load_table(split: str) -> pa.Table:
    path = DATA / f"{split}.arrow"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See research/README.md")
    return ipc.open_stream(pa.memory_map(str(path), "r")).read_all()


def image_feature(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        image = image.convert("L")
        width, height = image.size
        # Remove plot titles, axes, and margins so the model uses spectrogram
        # structure rather than rendering metadata.
        image = image.crop(
            (int(width * 0.08), int(height * 0.04), int(width * 0.98), int(height * 0.90))
        )
        image = image.resize((24, 16), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def extract_split(table: pa.Table) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    features: dict[str, np.ndarray] = {}
    paths: list[str] = []
    for representation in REPRESENTATIONS:
        struct_array = table[representation].combine_chunks()
        byte_array = struct_array.field("bytes")
        features[representation] = np.stack(
            [image_feature(value.as_py()) for value in byte_array]
        )
        if not paths:
            paths = struct_array.field("path").to_pylist()
    labels = np.asarray(table["label"].to_pylist(), dtype=np.int64)
    return features, labels, paths


def load_features() -> dict[str, object]:
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    output: dict[str, object] = {}
    for split in ("train", "validation", "test"):
        features, labels, paths = extract_split(load_table(split))
        for representation, values in features.items():
            output[f"{split}_{representation}"] = values
        output[f"{split}_labels"] = labels
        output[f"{split}_paths"] = np.asarray(paths)
    np.savez_compressed(CACHE, **output)
    return output


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for label in range(len(LABELS)):
        true_positive = np.sum((y_true == label) & (y_pred == label))
        false_positive = np.sum((y_true != label) & (y_pred == label))
        false_negative = np.sum((y_true == label) & (y_pred != label))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    error = 0.0
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        selected = (confidence > low) & (confidence <= high)
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def summarize(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    result: dict[str, object] = {
        "accuracy": float(np.mean(predicted == labels)),
        "macro_f1": macro_f1(labels, predicted),
        "ece_10_bins": expected_calibration_error(probabilities, labels),
    }
    abstention = {}
    for threshold in (0.50, 0.60, 0.70, 0.80):
        accepted = confidence >= threshold
        abstention[f"confidence_gte_{threshold:.2f}"] = {
            "coverage": float(accepted.mean()),
            "accuracy": float(np.mean(predicted[accepted] == labels[accepted])) if accepted.any() else None,
        }
    result["abstention"] = abstention
    result["per_class_recall"] = {
        LABELS[label]: float(np.mean(predicted[labels == label] == label))
        for label in range(len(LABELS))
    }
    return result


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def temperature_scale(validation_logits: np.ndarray, validation_labels: np.ndarray) -> float:
    temperatures = np.geomspace(0.25, 8.0, 161)
    losses = []
    for temperature in temperatures:
        probabilities = softmax(validation_logits / temperature)
        losses.append(-np.log(probabilities[np.arange(len(validation_labels)), validation_labels] + 1e-12).mean())
    return float(temperatures[int(np.argmin(losses))])


def train_linear(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    mean = x_train.mean(axis=0)
    standard_deviation = x_train.std(axis=0)
    standard_deviation[standard_deviation < 1e-5] = 1.0
    x_train = (x_train - mean) / standard_deviation
    x_validation = (x_validation - mean) / standard_deviation
    x_test = (x_test - mean) / standard_deviation

    train_tensor = torch.tensor(x_train, dtype=torch.float32)
    train_labels = torch.tensor(y_train, dtype=torch.long)
    validation_tensor = torch.tensor(x_validation, dtype=torch.float32)
    test_tensor = torch.tensor(x_test, dtype=torch.float32)
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    weights = torch.tensor(len(y_train) / (len(LABELS) * counts), dtype=torch.float32)

    model = torch.nn.Linear(x_train.shape[1], len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.003)
    loss_function = torch.nn.CrossEntropyLoss(weight=weights)
    generator = torch.Generator().manual_seed(SEED)
    best_state = None
    best_score = -1.0
    stale_epochs = 0

    for _epoch in range(90):
        model.train()
        permutation = torch.randperm(len(train_tensor), generator=generator)
        for start in range(0, len(train_tensor), 256):
            indices = permutation[start : start + 256]
            optimizer.zero_grad()
            loss = loss_function(model(train_tensor[indices]), train_labels[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_tensor).argmax(dim=1).numpy()
        score = macro_f1(y_validation, validation_prediction)
        if score > best_score + 1e-4:
            best_score = score
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 12:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_logits = model(validation_tensor).numpy()
        test_logits = model(test_tensor).numpy()
    temperature = temperature_scale(validation_logits, y_validation)
    return validation_logits, test_logits, temperature


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    data = load_features()
    y_train = data["train_labels"]
    y_validation = data["validation_labels"]
    y_test = data["test_labels"]

    majority_label = int(np.bincount(y_train).argmax())
    majority_probabilities = np.zeros((len(y_test), len(LABELS)), dtype=np.float32)
    majority_probabilities[:, majority_label] = 1.0
    results: dict[str, object] = {
        "question": "Which representation best generalizes across guzheng recording sources, and does calibrated abstention reduce errors?",
        "seed": SEED,
        "classes": LABELS,
        "sample_counts": {
            "train": int(len(y_train)),
            "validation": int(len(y_validation)),
            "test": int(len(y_test)),
        },
        "domain_evidence": {
            "train_path_prefixes": sorted(set(path.split("_")[0] for path in data["train_paths"].tolist())),
            "validation_path_prefixes": sorted(set(path.split("_")[0] for path in data["validation_paths"].tolist())),
            "test_path_prefixes": sorted(set(path.split("_")[0] for path in data["test_paths"].tolist())),
        },
        "models": {"majority": summarize(majority_probabilities, y_test)},
    }

    configurations = {name: (name,) for name in REPRESENTATIONS}
    configurations["fusion"] = REPRESENTATIONS
    for name, representations in configurations.items():
        def matrix(split: str) -> np.ndarray:
            return np.concatenate([data[f"{split}_{representation}"] for representation in representations], axis=1)

        validation_logits, test_logits, temperature = train_linear(
            matrix("train"), y_train, matrix("validation"), y_validation, matrix("test")
        )
        uncalibrated = summarize(softmax(test_logits), y_test)
        calibrated = summarize(softmax(test_logits / temperature), y_test)
        results["models"][name] = {
            "feature_dimensions": int(matrix("train").shape[1]),
            "temperature_selected_on_validation": temperature,
            "validation_macro_f1": macro_f1(y_validation, validation_logits.argmax(axis=1)),
            "test_uncalibrated": uncalibrated,
            "test_calibrated": calibrated,
        }
        print(
            f"{name:8s} test accuracy={calibrated['accuracy']:.3f} "
            f"macro-F1={calibrated['macro_f1']:.3f} ECE={calibrated['ece_10_bins']:.3f}"
        )

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
