from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"frame", "track_id", "class", "x", "y", "width", "height", "confidence"}


def load_domain_config(config_path: Path) -> dict[str, str]:
    """Читает нужные для конвейера простые поля YAML без внешней библиотеки.

    Конфиги предметных областей намеренно остаются человекочитаемыми YAML,
    но их базовые параметры не должны требовать PyYAML для запуска программы.
    """
    config: dict[str, str] = {}
    for line in config_path.read_text(encoding="utf-8").splitlines():
        if not line or line[0].isspace() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            config[key.strip()] = value
    required = {"domain", "fps", "coordinate_unit"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"В конфигурации отсутствуют поля: {', '.join(sorted(missing))}")
    return config


def make_demo_data() -> pd.DataFrame:
    """Минимальная синтетическая траектория для проверки конвейера."""
    rows = []
    for track_id, object_class, shift in [(1, "object_a", 0), (2, "object_b", 80)]:
        for frame in range(90):
            rows.append({
                "frame": frame, "track_id": track_id, "class": object_class,
                "x": shift + frame * 1.2, "y": 120 + frame * 0.4,
                "width": 42, "height": 66, "confidence": 0.95,
            })
    return pd.DataFrame(rows)


def validate_and_normalize(detections: pd.DataFrame, fps: float) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(detections.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {', '.join(sorted(missing))}")
    data = detections.copy()
    if "time_s" not in data:
        data["time_s"] = data["frame"] / fps
    data["center_x"] = data["x"] + data["width"] / 2
    data["center_y"] = data["y"] + data["height"] / 2
    return data.sort_values(["track_id", "frame"]).reset_index(drop=True)


def extract_features(data: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    for track_id, track in data.groupby("track_id", sort=False):
        track = track.copy()
        dt = track["time_s"].diff()
        dx = track["center_x"].diff()
        dy = track["center_y"].diff()
        track["step_distance"] = (dx.pow(2) + dy.pow(2)).pow(0.5).fillna(0)
        track["speed"] = (track["step_distance"] / dt).where(dt > 0, 0).fillna(0)
        track["track_id"] = track_id
        chunks.append(track)
    return pd.concat(chunks, ignore_index=True)


def build_model(features: pd.DataFrame, domain: str, unit: str) -> dict:
    per_track = features.groupby("track_id").agg(
        object_class=("class", "first"),
        frames=("frame", "count"),
        duration_s=("time_s", lambda values: float(values.max() - values.min())),
        total_distance=("step_distance", "sum"),
        mean_speed=("speed", "mean"),
        median_speed=("speed", "median"),
    ).reset_index()
    return {
        "domain": domain,
        "coordinate_unit": unit,
        "model_type": "descriptive_kinematic_baseline",
        "tracks": per_track.to_dict(orient="records"),
        "population": {
            "track_count": int(len(per_track)),
            "mean_speed": float(per_track["mean_speed"].mean()),
            "mean_total_distance": float(per_track["total_distance"].mean()),
        },
    }


def run_csv_analysis(input_csv: Path, domain: str, root: Path | None = None, output_dir: Path | None = None) -> Path:
    """Выполняет общий конвейер и возвращает папку с результатами.

    Функция используется и командной строкой, и графическим интерфейсом.
    """
    root = root or Path(__file__).resolve().parents[2]
    config_path = root / "configs" / "domains" / f"{domain}.yaml"
    config = load_domain_config(config_path)
    detections = pd.read_csv(input_csv)
    clean = validate_and_normalize(detections, float(config["fps"]))
    features = extract_features(clean)
    output_dir = output_dir or root / "outputs" / domain
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / "trajectory_features.csv", index=False)
    model = build_model(features, config["domain"], config["coordinate_unit"])
    (output_dir / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Универсальный анализ треков: CSV → признаки → модель")
    parser.add_argument("--domain", default="generic", choices=["humans", "animals", "generic"])
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--demo", action="store_true", help="Запустить на синтетических данных")
    args = parser.parse_args()
    if not args.input_csv and not args.demo:
        parser.error("укажите --input-csv или --demo")

    root = Path(__file__).resolve().parents[2]
    if args.demo:
        demo_path = root / "data" / "interim" / "demo_detections.csv"
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        make_demo_data().to_csv(demo_path, index=False)
        args.input_csv = demo_path
    output_dir = run_csv_analysis(args.input_csv, args.domain, root)
    print(f"Готово: {output_dir}")


if __name__ == "__main__":
    main()
