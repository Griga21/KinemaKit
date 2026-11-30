"""Реальная обработка видео моделями RTMPose и ViTPose через MMPose."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    from .pipeline import run_csv_analysis
except ImportError:  # Поддержка запуска gui.py напрямую из IDE.
    from pipeline import run_csv_analysis

POSE_ALIASES = {"rtmpose": "human", "vitpose": "vitpose"}
COCO_SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


class CentroidTracker:
    """Лёгкий трекер: присваивает один ID одному человеку между кадрами."""
    def __init__(self, distance_limit: float = 130.0):
        self.distance_limit = distance_limit
        self.next_id = 1
        self.centers: dict[int, tuple[float, float]] = {}

    def assign(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned: list[int] = []
        unused = set(self.centers)
        for x, y, width, height in boxes:
            center = (x + width / 2, y + height / 2)
            candidates = [(np.hypot(center[0] - self.centers[track][0], center[1] - self.centers[track][1]), track) for track in unused]
            if candidates and min(candidates)[0] <= self.distance_limit:
                track_id = min(candidates)[1]
                unused.remove(track_id)
            else:
                track_id = self.next_id
                self.next_id += 1
            self.centers[track_id] = center
            assigned.append(track_id)
        return assigned


def _people(predictions: object) -> list[dict]:
    """Нормализует формат MMPose для изображения и для видеопотока."""
    if not isinstance(predictions, list):
        return []
    if predictions and isinstance(predictions[0], list):
        return predictions[0]
    return predictions


def _bbox(person: dict) -> tuple[float, float, float, float, float] | None:
    raw = np.asarray(person.get("bbox", [])).reshape(-1)
    if len(raw) < 4:
        return None
    x1, y1, x2, y2 = map(float, raw[:4])
    score = float(np.asarray(person.get("bbox_score", [1.0])).reshape(-1)[0])
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1), score


def _draw_pose(frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray) -> None:
    points = keypoints.astype(int)
    for a, b in COCO_SKELETON:
        if a < len(points) and b < len(points) and scores[a] >= 0.3 and scores[b] >= 0.3:
            cv2.line(frame, tuple(points[a]), tuple(points[b]), (0, 220, 255), 2)
    for index, point in enumerate(points):
        if scores[index] >= 0.3:
            cv2.circle(frame, tuple(point), 3, (255, 90, 50), -1)


def _trajectory_image(width: int, height: int, history: dict[int, list[tuple[float, float]]]) -> np.ndarray:
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)
    colors = [(68, 210, 255), (131, 255, 130), (255, 170, 70), (210, 120, 255)]
    for number, (track_id, points) in enumerate(history.items()):
        color = colors[number % len(colors)]
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2)
        if points:
            cv2.putText(canvas, f"ID {track_id}", tuple(map(int, points[-1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return canvas


def run_pose_analysis(
    video: Path, model_id: str, domain: str, output_dir: Path,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Path]:
    """Создаёт CSV, видео со скелетом и PNG траекторий из одного ролика.

    Стандартные RTMPose/ViTPose веса MMPose размечают людей (COCO-17).
    Для животных нужны отдельно обученные веса и конфиг AnimalPose.
    """
    if model_id not in POSE_ALIASES:
        raise ValueError(f"Неподдерживаемая модель: {model_id}")
    if domain != "humans":
        raise ValueError("Текущие готовые веса RTMPose/ViTPose размечают людей. Для животных подключите AnimalPose-веса и конфиг.")
    try:
        from mmpose.apis import MMPoseInferencer
    except ImportError as error:
        raise RuntimeError("MMPose не установлен. Выполните: python -m mim install 'mmpose>=1.1.0'") from error

    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("Не удалось открыть видеофайл.")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_dir / "pose_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracker = CentroidTracker()
    detections, keypoint_rows, history = [], [], {}
    started = time.perf_counter()
    inferencer = MMPoseInferencer(pose2d=POSE_ALIASES[model_id], device="cuda:0" if _cuda_available() else "cpu")

    try:
        results = inferencer(str(video), return_vis=False, show_progress=False)
        for frame_no, result in enumerate(results):
            ok, frame = capture.read()
            if not ok:
                break
            people = _people(result.get("predictions", []))
            parsed = [(person, box) for person in people if (box := _bbox(person))]
            ids = tracker.assign([box[:4] for _, box in parsed])
            for (person, (x, y, box_w, box_h, confidence)), track_id in zip(parsed, ids):
                time_s = frame_no / fps
                detections.append({"frame": frame_no, "time_s": time_s, "track_id": track_id, "class": "person", "x": x, "y": y, "width": box_w, "height": box_h, "confidence": confidence})
                history.setdefault(track_id, []).append((x + box_w / 2, y + box_h / 2))
                keypoints = np.asarray(person.get("keypoints", []), dtype=float).reshape(-1, 2)
                scores = np.asarray(person.get("keypoint_scores", np.ones(len(keypoints))), dtype=float).reshape(-1)
                _draw_pose(frame, keypoints, scores)
                cv2.rectangle(frame, (int(x), int(y)), (int(x + box_w), int(y + box_h)), (80, 255, 80), 2)
                cv2.putText(frame, f"ID {track_id}", (int(x), max(18, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 2)
                for keypoint_id, (point, score) in enumerate(zip(keypoints, scores)):
                    keypoint_rows.append({"frame": frame_no, "time_s": time_s, "track_id": track_id, "keypoint_id": keypoint_id, "x": point[0], "y": point[1], "confidence": score})
            writer.write(frame)
            if progress and frame_no % 5 == 0:
                progress(min(99, round((frame_no + 1) * 100 / frame_count)), f"Обработано кадров: {frame_no + 1}/{frame_count}")
    finally:
        capture.release()
        writer.release()

    if not detections:
        raise RuntimeError("Модель не обнаружила людей в видео; CSV не создан.")
    detections_path = output_dir / "detections.csv"
    pd.DataFrame(detections).to_csv(detections_path, index=False)
    pd.DataFrame(keypoint_rows).to_csv(output_dir / "keypoints.csv", index=False)
    trajectories_path = output_dir / "trajectories.png"
    cv2.imwrite(str(trajectories_path), _trajectory_image(width, height, history))
    run_csv_analysis(detections_path, domain, output_dir=output_dir)
    elapsed = time.perf_counter() - started
    summary = {"model": model_id, "video": str(video), "frames": frame_count, "processed_frames": max((row["frame"] for row in detections), default=-1) + 1, "inference_time_s": elapsed, "inference_fps": frame_count / elapsed if elapsed else 0, "tracked_objects": len(history), "mean_keypoint_confidence": float(pd.DataFrame(keypoint_rows)["confidence"].mean())}
    summary_path = output_dir / "benchmark.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress:
        progress(100, "Анализ завершён")
    return {"detections": detections_path, "keypoints": output_dir / "keypoints.csv", "overlay": output_dir / "pose_overlay.mp4", "trajectories": trajectories_path, "summary": summary_path}


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False
