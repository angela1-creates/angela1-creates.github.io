"""Pose-estimation stability and abstention MVP on public climbing videos."""

from __future__ import annotations

import json
import csv
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tmp" / "research-data" / "beta-safe"
VIDEOS = DATA / "videos"
MODEL = DATA / "movenet-singlepose-lightning.onnx"
RESULTS = Path(__file__).with_name("results.json")
FRAME_SIZE = 192
KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def video_fps(video: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        check=True, capture_output=True, text=True,
    )
    return float(Fraction(result.stdout.strip()))


def frames(video: Path, sample_every_seconds: int = 3, limit: int = 30) -> list[tuple[int, np.ndarray]]:
    command = [
        "ffmpeg", "-loglevel", "error", "-i", str(video),
        "-vf", (
            f"fps=1/{sample_every_seconds},"
            f"scale={FRAME_SIZE}:{FRAME_SIZE}:force_original_aspect_ratio=decrease,"
            f"pad={FRAME_SIZE}:{FRAME_SIZE}:(ow-iw)/2:(oh-ih)/2"
        ),
        "-frames:v", str(limit), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = FRAME_SIZE * FRAME_SIZE * 3
    count = len(result.stdout) // frame_bytes
    array = np.frombuffer(result.stdout[: count * frame_bytes], dtype=np.uint8)
    fps = video_fps(video)
    return [
        (round(index * sample_every_seconds * fps), frame.copy())
        for index, frame in enumerate(array.reshape(count, FRAME_SIZE, FRAME_SIZE, 3))
    ]


def parse_ranges(value: str) -> list[tuple[int, int]]:
    output = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        start, end = item.split("-")
        output.append((int(start), int(end)))
    return output


def load_contact_visibility(video: Path) -> dict[str, list[tuple[int, int, list[tuple[int, int]]]]]:
    relative = video.relative_to(VIDEOS)
    annotation = DATA / "annotations" / relative.with_name(f"{relative.stem}_holdUsage.csv")
    output: dict[str, list[tuple[int, int, list[tuple[int, int]]]]] = {
        "left_wrist": [], "right_wrist": [], "left_ankle": [], "right_ankle": []
    }
    if not annotation.exists():
        return output
    limb_names = {"lh": "left_wrist", "rh": "right_wrist", "lf": "left_ankle", "rf": "right_ankle"}
    with annotation.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        limb_column = reader.fieldnames[0] if reader.fieldnames else ""
        for row in reader:
            limb = row[limb_column].split()[0]
            if limb in limb_names:
                output[limb_names[limb]].append(
                    (int(row["startFrame"]), int(row["endFrame"]), parse_ranges(row["framesOccluded"]))
                )
    return output


def low_resolution(frame: np.ndarray) -> np.ndarray:
    # Area-like 4x reduction followed by nearest-neighbor enlargement.
    small = frame.reshape(48, 4, 48, 4, 3).mean(axis=(1, 3)).astype(np.uint8)
    return np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)


def occluded(frame: np.ndarray, clean_pose: np.ndarray) -> np.ndarray:
    output = frame.copy()
    reliable = clean_pose[:, 2] >= 0.20
    if not reliable.any():
        output[58:134, 58:134] = 0
        return output
    xs = clean_pose[reliable, 1] * FRAME_SIZE
    ys = clean_pose[reliable, 0] * FRAME_SIZE
    center_x, center_y = int(np.median(xs)), int(np.median(ys))
    half_width, half_height = 28, 38
    output[max(0, center_y - half_height) : min(FRAME_SIZE, center_y + half_height),
           max(0, center_x - half_width) : min(FRAME_SIZE, center_x + half_width)] = 0
    return output


def infer(session: ort.InferenceSession, frame: np.ndarray) -> np.ndarray:
    input_info = session.get_inputs()[0]
    if "int32" in input_info.type:
        value = frame[np.newaxis].astype(np.int32)
    else:
        value = frame[np.newaxis].astype(np.float32)
    output = session.run(None, {input_info.name: value})[0]
    return np.asarray(output).reshape(-1, 3)[:17]


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    if not MODEL.exists():
        raise FileNotFoundError(f"Missing {MODEL}. See research/README.md")
    video_paths = sorted(VIDEOS.glob("**/*.mp4"))
    if not video_paths:
        raise FileNotFoundError(f"No videos found beneath {VIDEOS}")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    conditions: dict[str, list[dict[str, float | str]]] = {
        "low_light": [], "low_resolution": [], "occlusion": []
    }
    clean_confidences: list[float] = []
    natural_visibility: dict[str, list[float]] = {"visible_contact": [], "occluded_contact": []}
    frame_count = 0

    for video in video_paths:
        relative_video = str(video.relative_to(VIDEOS)).replace("\\", "/")
        contact_visibility = load_contact_visibility(video)
        for frame_number, frame in frames(video):
            clean = infer(session, frame)
            clean_confidences.extend(clean[:, 2].tolist())
            for keypoint_name, intervals in contact_visibility.items():
                matching = [interval for interval in intervals if interval[0] <= frame_number <= interval[1]]
                if not matching:
                    continue
                is_occluded = any(
                    start <= frame_number <= end
                    for _, _, occluded_ranges in matching
                    for start, end in occluded_ranges
                )
                natural_visibility["occluded_contact" if is_occluded else "visible_contact"].append(
                    float(clean[KEYPOINTS.index(keypoint_name), 2])
                )
            variants = {
                "low_light": np.clip(frame.astype(np.float32) * 0.35, 0, 255).astype(np.uint8),
                "low_resolution": low_resolution(frame),
                "occlusion": occluded(frame, clean),
            }
            for name, variant in variants.items():
                pose = infer(session, variant)
                displacement = np.linalg.norm(pose[:, :2] - clean[:, :2], axis=1)
                for keypoint, confidence, error in zip(KEYPOINTS, pose[:, 2], displacement):
                    conditions[name].append({
                        "video": relative_video,
                        "keypoint": keypoint,
                        "confidence": float(confidence),
                        "normalized_displacement": float(error),
                    })
            frame_count += 1

    output: dict[str, object] = {
        "question": "How stable is accessible monocular pose estimation on climbing footage under common recording degradations, and can confidence support abstention?",
        "model": "MoveNet SinglePose Lightning",
        "videos": [str(path.relative_to(VIDEOS)).replace("\\", "/") for path in video_paths],
        "frames": frame_count,
        "reference_warning": "Displacement is measured against the model's clean-frame prediction, not anatomical ground truth.",
        "clean_mean_keypoint_confidence": float(np.mean(clean_confidences)),
        "natural_contact_occlusion": {
            name: {
                "observations": len(values),
                "mean_confidence": float(np.mean(values)) if values else None,
                "fraction_confidence_gte_0.30": float(np.mean(np.asarray(values) >= 0.30)) if values else None,
            }
            for name, values in natural_visibility.items()
        },
        "conditions": {},
    }
    for name, records in conditions.items():
        confidence = np.asarray([record["confidence"] for record in records], dtype=np.float64)
        error = np.asarray([record["normalized_displacement"] for record in records], dtype=np.float64)
        summary: dict[str, object] = {
            "mean_confidence": float(confidence.mean()),
            "mean_normalized_displacement": float(error.mean()),
            "p90_normalized_displacement": float(np.quantile(error, 0.90)),
            "confidence_vs_negative_error_correlation": correlation(confidence, -error),
            "abstention": {},
        }
        for threshold in (0.20, 0.30, 0.50, 0.70):
            accepted = confidence >= threshold
            summary["abstention"][f"confidence_gte_{threshold:.2f}"] = {
                "coverage": float(accepted.mean()),
                "mean_normalized_displacement": float(error[accepted].mean()) if accepted.any() else None,
                "p90_normalized_displacement": float(np.quantile(error[accepted], 0.90)) if accepted.any() else None,
            }
        output["conditions"][name] = summary

    RESULTS.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
