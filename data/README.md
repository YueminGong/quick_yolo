# 数据集目录

## 当前结构

```text
data/
  frames/                 # 视频抽帧原图（未标注池）
  trains/                 # 原始标注备份（LabelImg 导出）
  dataset/                # YOLO 训练用数据集
    images/train/         # 训练集图片（8）
    images/val/           # 验证集图片（2）
    labels/train/
    labels/val/
```

标签格式：`class_id x_center y_center width height`（均归一化到 0~1）。

类别见 `configs/data.yaml`。原始标注里 class_id 为 15，整理时已统一改为 0。
