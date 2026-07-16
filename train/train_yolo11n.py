"""YOLO11n 训练脚本。"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo11n.pt"
DEFAULT_DATA = ROOT / "configs" / "data.yaml"


def _resolve_data_yaml(data: str | Path) -> Path:
    """确保 data.yaml 里的 path 为绝对路径，避免 Ultralytics 拼到 ~/datasets。"""
    data_yaml = Path(data).expanduser().resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {data_yaml}")

    with data_yaml.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_path = Path(cfg.get("path") or ".")
    if not raw_path.is_absolute():
        # 相对路径优先相对项目根目录解析
        candidate = (ROOT / raw_path).resolve()
        if not candidate.exists():
            candidate = (data_yaml.parent / raw_path).resolve()
        cfg["path"] = str(candidate)
        with data_yaml.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    dataset_root = Path(cfg["path"])
    for split in ("train", "val"):
        split_rel = cfg.get(split)
        if not split_rel:
            continue
        split_dir = dataset_root / split_rel
        if not split_dir.exists():
            raise FileNotFoundError(f"数据集目录不存在: {split_dir}")

    return data_yaml


def train(
    model: str | Path = DEFAULT_MODEL,
    data: str | Path = DEFAULT_DATA,
    *,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str | int = 0,
    project: str | Path = ROOT / "runs" / "train",
    name: str = "yolo11n",
    workers: int = 8,
    resume: bool = False,
):
    """
    使用 YOLO11n 训练检测模型。

    Args:
        model: 预训练权重路径，或 ultralytics 模型名（如 yolo11n.pt）。
        data: 数据集 yaml 配置路径。
        epochs: 训练轮数。
        imgsz: 输入图像尺寸。
        batch: batch size。
        device: GPU 编号或 'cpu'。
        project: 训练结果根目录。
        name: 本次实验名称。
        workers: DataLoader 进程数。
        resume: 是否从上次中断处继续。
    """
    data_yaml = _resolve_data_yaml(data)
    model_path = Path(model)
    # 本地不存在时交给 ultralytics 按名称自动下载
    yolo = YOLO(str(model_path) if model_path.is_file() else str(model))

    return yolo.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
        workers=workers,
        resume=resume,
        exist_ok=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11n 训练")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="预训练权重路径，默认 models/yolo11n.pt；不存在时用名称自动下载",
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="数据集 yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU id 或 cpu")
    parser.add_argument("--project", default=str(ROOT / "runs" / "train"))
    parser.add_argument("--name", default="yolo11n")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="从上次中断处继续")
    args = parser.parse_args()

    device: str | int = int(args.device) if args.device.isdigit() else args.device
    train(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
