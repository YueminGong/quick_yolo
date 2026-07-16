"""YOLO11n 识别 / 推理脚本。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "yolo11n.pt"


def predict(
    source: str | Path,
    weights: str | Path = DEFAULT_WEIGHTS,
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    device: str | int = 0,
    project: str | Path = ROOT / "runs" / "detect",
    name: str = "predict",
    save: bool = True,
    save_txt: bool = False,
    show: bool = False,
):
    """
    使用 YOLO11n 对图片 / 视频 / 目录做目标检测。

    Args:
        source: 输入源（图片、视频、目录或摄像头索引如 '0'）。
        weights: 权重路径。
        imgsz: 推理尺寸。
        conf: 置信度阈值。
        iou: NMS IoU 阈值。
        device: GPU 编号或 'cpu'。
        project: 结果根目录。
        name: 本次实验名称。
        save: 是否保存可视化结果。
        save_txt: 是否保存 YOLO 格式标签。
        show: 是否弹窗显示。
    """
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"权重不存在: {weights}\n"
            f"请将 yolo11n.pt 放到 models/，或传入 --weights"
        )

    model = YOLO(str(weights))
    return model.predict(
        source=str(source),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        project=str(project),
        name=name,
        save=save,
        save_txt=save_txt,
        show=show,
        exist_ok=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11n 识别")
    parser.add_argument(
        "source",
        help="图片 / 视频 / 目录路径，或摄像头索引（如 0）",
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS),
        help="权重路径，默认 models/yolo11n.pt",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0", help="GPU id 或 cpu")
    parser.add_argument("--project", default=str(ROOT / "runs" / "detect"))
    parser.add_argument("--name", default="predict")
    parser.add_argument("--save-txt", action="store_true", help="保存 txt 标签")
    parser.add_argument("--no-save", action="store_true", help="不保存可视化结果")
    parser.add_argument("--show", action="store_true", help="弹窗显示")
    args = parser.parse_args()

    device: str | int = int(args.device) if args.device.isdigit() else args.device
    predict(
        source=args.source,
        weights=args.weights,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        project=args.project,
        name=args.name,
        save=not args.no_save,
        save_txt=args.save_txt,
        show=args.show,
    )


if __name__ == "__main__":
    main()
