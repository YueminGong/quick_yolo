# quick_yolo

基于 YOLO11n 的目标检测快速流程：视频抽帧 → 标注 → 整理数据集 → 训练 → 视频验证。

当前示例类别：`black lever handle`（已整理 10 张标注：train 8 / val 2）。

## 目录结构

```text
quick_yolo/
├── tool/                      # 工具
│   └── video_to_frames.py     # 视频抽帧
├── models/                    # 权重目录（本地放入 yolo11n.pt）
├── configs/
│   └── data.yaml              # 数据集配置
├── data/
│   ├── frames/                # 抽帧原图（不入库，本地生成）
│   ├── trains/                # 原始标注备份
│   └── dataset/               # YOLO 训练数据集
│       ├── images/train|val/
│       └── labels/train|val/
├── train/
│   └── train_yolo11n.py       # 训练
├── detect/
│   └── predict.py             # 识别 / 推理
├── video_source/              # 原始视频（不入库，本地放置）
├── runs/                      # 训练与推理输出（自动生成，不入库）
└── requirements.txt
```

---

## 使用流程

### 1. 环境准备

```bash
git clone <你的仓库地址>
cd quick_yolo
pip install -r requirements.txt
```

将 `yolo11n.pt` 放到 `models/`。若本地没有，训练时也会按名称自动下载。

> 视频、抽帧图、权重、`runs/` 默认被 `.gitignore` 忽略，需自行放在本地。

### 2. 准备视频并抽帧

把待处理视频放到 `video_source/`（例如 `video_source/head_video.mp4`），然后抽帧：

```bash
# 全部帧
python tool/video_to_frames.py video_source/head_video.mp4 -o data/frames

# 或每隔 5 帧取一帧（数据量更可控）
python tool/video_to_frames.py video_source/head_video.mp4 -o data/frames --every-n 5
```

### 3. 标注

用 LabelImg / Labelme 等工具对 `data/frames/` 中的图片做 YOLO 格式标注。

建议：

- 类别名与 `configs/data.yaml` 中 `names` 保持一致
- 单类别时，标签里的 `class_id` 应为 `0`
- 标注文件可先放在 `data/trains/` 备份

标签格式：

```text
class_id x_center y_center width height
```

数值均归一化到 `0~1`。

### 4. 整理成 YOLO 数据集

最终目录需为：

```text
data/dataset/
  images/train/   xxx.jpg
  images/val/     xxx.jpg
  labels/train/   xxx.txt   # 与图片同名
  labels/val/     xxx.txt
```

然后确认 `configs/data.yaml`：

```yaml
path: data/dataset
train: images/train
val: images/val

names:
  0: black lever handle
```

`path` 写相对项目根目录即可；训练脚本会自动转成绝对路径。

本仓库已包含一份示例数据集（10 张），可直接进入下一步训练。

### 5. 训练

```bash
python train/train_yolo11n.py \
  --data configs/data.yaml \
  --model models/yolo11n.pt \
  --epochs 100 \
  --batch 4 \
  --imgsz 640 \
  --device 0
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--epochs` | 训练轮数 |
| `--batch` | batch size，显存不够就调小 |
| `--imgsz` | 输入尺寸 |
| `--device` | GPU 编号，或 `cpu` |
| `--resume` | 从上次中断处继续 |

最佳权重：`runs/train/yolo11n/weights/best.pt`

> 样本很少时容易过拟合，建议继续多标一些帧再训。

### 6. 用视频验证

```bash
python detect/predict.py video_source/head_video.mp4 \
  --weights runs/train/yolo11n/weights/best.pt \
  --conf 0.25 \
  --device 0
```

也可测单张图 / 目录 / 摄像头：

```bash
# 图片
python detect/predict.py data/dataset/images/val/frame_000119.jpg \
  --weights runs/train/yolo11n/weights/best.pt

# 摄像头
python detect/predict.py 0 --weights runs/train/yolo11n/weights/best.pt --show
```

结果默认保存在 `runs/detect/predict/`。

---

## 快速复现（已有示例数据）

若只想用仓库里现成的 10 张标注跑通一遍：

```bash
pip install -r requirements.txt

# 1) 训练
python train/train_yolo11n.py \
  --data configs/data.yaml \
  --model models/yolo11n.pt \
  --epochs 100 \
  --batch 4 \
  --device 0

# 2) 视频验证（需本地准备 video_source/head_video.mp4）
python detect/predict.py video_source/head_video.mp4 \
  --weights runs/train/yolo11n/weights/best.pt \
  --conf 0.25 \
  --device 0
```
