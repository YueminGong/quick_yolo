"""将视频切成一帧一帧的图片。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def video_to_frames(
    video_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    prefix: str = "frame",
    ext: str = "jpg",
    every_n: int = 1,
    max_frames: int | None = None,
) -> list[Path]:
    """
    将视频逐帧导出为图片。

    Args:
        video_path: 输入视频路径。
        output_dir: 输出目录；默认为「视频同名目录」。
        prefix: 输出文件名前缀，如 frame_000000.jpg。
        ext: 图片扩展名，jpg / png。
        every_n: 每隔 N 帧保存一帧（1 表示全部保存）。
        max_frames: 最多保存多少帧；None 表示不限制。

    Returns:
        已保存图片路径列表。
    """
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在: {video_path}")
    if every_n < 1:
        raise ValueError("every_n 必须 >= 1")

    if output_dir is None:
        output_dir = video_path.with_suffix("")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = ext.lstrip(".").lower()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    saved: list[Path] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % every_n == 0:
                out_path = output_dir / f"{prefix}_{len(saved):06d}.{ext}"
                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(f"写入失败: {out_path}")
                saved.append(out_path)
                if max_frames is not None and len(saved) >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="将视频切成一帧一帧的图片")
    parser.add_argument("video", help="输入视频路径")
    parser.add_argument("-o", "--output", default=None, help="输出目录")
    parser.add_argument("--prefix", default="frame", help="文件名前缀")
    parser.add_argument("--ext", default="jpg", choices=["jpg", "png", "jpeg"])
    parser.add_argument("--every-n", type=int, default=1, help="每隔 N 帧保存一帧")
    parser.add_argument("--max-frames", type=int, default=None, help="最多保存帧数")
    args = parser.parse_args()

    paths = video_to_frames(
        args.video,
        args.output,
        prefix=args.prefix,
        ext=args.ext,
        every_n=args.every_n,
        max_frames=args.max_frames,
    )
    print(f"已保存 {len(paths)} 帧 -> {paths[0].parent if paths else '(空)'}")


if __name__ == "__main__":
    main()
