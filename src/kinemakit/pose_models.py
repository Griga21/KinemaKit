"""Единый реестр моделей оценки позы и задания на их запуск."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_CONFIG = PROJECT_ROOT / "configs" / "pose_models.json"


def available_models() -> dict[str, dict]:
    return json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))


def create_video_requests(video: Path, domain: str, model_ids: list[str]) -> list[Path]:
    """Создаёт независимое задание на инференс для каждой выбранной модели.

    Папки запусков не пересекаются: это сохраняет честное сравнение RTMPose
    и ViTPose по скорости, уверенности ключевых точек и качеству трекинга.
    """
    registry = available_models()
    invalid = set(model_ids) - registry.keys()
    if invalid:
        raise ValueError(f"Неизвестные модели: {', '.join(sorted(invalid))}")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    requests: list[Path] = []
    for model_id in model_ids:
        model = registry[model_id]
        target = PROJECT_ROOT / "outputs" / domain / "runs" / run_id / model_id
        target.mkdir(parents=True, exist_ok=True)
        request = {
            "run_id": run_id,
            "video_path": str(video),
            "domain": domain,
            "pose_model": model_id,
            "pose_model_name": model["display_name"],
            "weights": model["weights"],
            "expected_output_csv": str(target / "detections.csv"),
            "benchmark_metrics": [
                "inference_time_s", "inference_fps", "mean_keypoint_confidence",
                "detected_frames", "tracked_objects", "keypoint_error_px"
            ],
            "next_step": "run_detector_tracker_and_pose_estimator_then_export_csv"
        }
        request_path = target / "video_analysis_request.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        requests.append(request_path)
    return requests
