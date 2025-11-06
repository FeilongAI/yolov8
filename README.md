# YOLOv8游戏物品识别训练完整指南

这是一套完整的YOLOv8训练流程，专门为"每个物品只有一张图片"的场景设计。

## 📋 目录

1. [环境准备](#环境准备)
2. [快速开始](#快速开始)
3. [详细步骤](#详细步骤)
4. [数据标注](#数据标注)
5. [训练配置](#训练配置)
6. [使用模型](#使用模型)
7. [常见问题](#常见问题)

---

## 🔧 环境准备

### 1. 安装Python依赖

```bash
# 安装YOLOv8
pip install ultralytics

# 安装数据增强库
pip install albumentations

# 安装图像处理库
pip install opencv-python

# 安装其他依赖
pip install pillow numpy pyyaml
```

### 2. 检查CUDA（可选，但强烈推荐）

```bash
# 检查是否有GPU
python -c "import torch; print(torch.cuda.is_available())"
```

如果输出`True`，说明可以使用GPU加速训练。

---

## 🚀 快速开始

### 完整流程（5步）

```bash
# 步骤1: 创建项目结构
python yolov8_training_project.py

# 步骤2: 准备和标注数据
# (手动操作，见下方详细说明)

# 步骤3: 数据增强
python augment_data.py

# 步骤4: 准备训练数据集
python prepare_dataset.py

# 步骤5: 训练模型
python train_model.py

# 测试模型
python test_model.py
```

---

## 📝 详细步骤

### 步骤1: 创建项目结构

```bash
python yolov8_training_project.py
```

这会创建以下目录结构：

```
game_items_detection/
├── original_images/      # 放置原始单个物品图片
├── labeled_images/       # 标注用的图片
├── labeled_labels/       # 标注生成的txt文件
├── augmented/           # 增强后的数据
├── dataset/             # 训练数据集
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── models/              # 训练好的模型
└── data.yaml            # 数据集配置文件
```

### 步骤2: 准备物品图片

将你的单个物品图片放入 `game_items_detection/original_images/` 目录。

**图片命名规范：**
```
item_001.png
item_002.png
item_003.png
...
```

**注意：** 每个物品只需要一张清晰的图片即可。

---

## 🏷️ 数据标注

### 方法A: 使用LabelImg（推荐新手）

**1. 安装LabelImg**
```bash
pip install labelImg
```

**2. 运行LabelImg**
```bash
labelImg
```

**3. 标注步骤**
1. 点击 "Open Dir" 打开 `game_items_detection/original_images/`
2. 点击 "Change Save Dir" 选择 `game_items_detection/labeled_labels/`
3. 确保左侧选择了 "YOLO" 格式
4. 按 `W` 键开始画框
5. 为每个物品画框并输入类别名称
6. 按 `Ctrl+S` 保存
7. 按 `D` 键切换到下一张图片

**标注技巧：**
- 框要尽可能紧贴物品边缘
- 确保每个物品都被框住
- 类别名称要保持一致（如：hat_001, hat_002）

**标注后的文件：**
```
labeled_images/
  ├── item_001.png
  └── item_002.png

labeled_labels/
  ├── item_001.txt  # YOLO格式标注
  └── item_002.txt
```

### 方法B: 使用Roboflow（推荐，更简单）

**1. 访问Roboflow**
- 网址：https://roboflow.com
- 创建免费账号

**2. 创建项目**
1. 点击 "Create New Project"
2. 选择 "Object Detection"
3. 上传你的图片

**3. 在线标注**
1. 点击图片开始标注
2. 画框并标记类别
3. 标注完成后点击 "Add N images to Dataset"

**4. 导出数据**
1. 选择 "Export"
2. 格式选择 "YOLO v8"
3. 下载数据集
4. 解压后将图片放入 `labeled_images/`，标注放入 `labeled_labels/`

### YOLO标注格式说明

每个txt文件的格式：
```
class_id x_center y_center width height
```

示例（`item_001.txt`）：
```
0 0.5 0.3 0.2 0.15
1 0.7 0.6 0.18 0.12
```

- 所有坐标都是归一化的（0-1之间）
- class_id 是类别的索引（从0开始）

---

## 🔄 步骤3: 数据增强

由于每个物品只有一张图片，我们需要通过数据增强生成更多训练样本。

```bash
python augment_data.py
```

**这个脚本会：**
- 读取 `labeled_images/` 和 `labeled_labels/`
- 为每张图片生成20个增强版本
- 应用随机的亮度、对比度、旋转、翻转等变换
- 保存到 `augmented/` 目录

**增强效果包括：**
- 亮度和对比度调整
- 色调、饱和度、明度变化
- 旋转（±15度）
- 水平/垂直翻转
- 高斯模糊/运动模糊
- 添加噪声
- 随机缩放
- 透视变换

**自定义增强数量：**

编辑 `augment_data.py` 中的参数：
```python
augmenter = DataAugmenter(
    augmentations_per_image=30  # 改为30个增强版本
)
```

---

## 📦 步骤4: 准备训练数据集

```bash
python prepare_dataset.py
```

**这个脚本会：**
- 将增强后的数据划分为训练集（80%）和验证集（20%）
- 自动检查数据完整性
- 生成最终的训练数据集结构

---

## 🎯 步骤5: 训练模型

```bash
python train_model.py
```

### 训练参数说明

在 `train_model.py` 中可以调整：

```python
trainer = ModelTrainer(
    model_size="n",  # 模型大小：n/s/m/l/x
)

trainer.train(
    epochs=200,       # 训练轮数（建议100-300）
    batch_size=16,    # 批次大小（根据显存调整）
    image_size=640,   # 图片尺寸
    patience=50,      # 早停耐心值
)
```

**模型大小对比：**

| 模型 | 大小 | 速度 | 精度 | 推荐场景 |
|------|------|------|------|----------|
| YOLOv8n | 最小 | 最快 | 较低 | 实时检测、移动设备 |
| YOLOv8s | 小 | 快 | 中等 | 通用场景 |
| YOLOv8m | 中 | 中等 | 较高 | 平衡性能 |
| YOLOv8l | 大 | 慢 | 高 | 高精度要求 |
| YOLOv8x | 最大 | 最慢 | 最高 | 最高精度要求 |

**GPU显存参考：**
- 4GB显存：batch_size=8, model_size="n"
- 6GB显存：batch_size=16, model_size="s"
- 8GB显存：batch_size=16, model_size="m"
- 12GB+显存：batch_size=32, model_size="l"

### 训练过程

训练会显示类似输出：
```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/200      2.5G      1.234      2.345      1.123         32        640
  2/200      2.5G      1.123      2.123      1.023         32        640
  ...
```

**关键指标：**
- `box_loss`: 边界框损失（越小越好）
- `cls_loss`: 分类损失（越小越好）
- `mAP50`: 主要评估指标（越大越好）

### 训练结果

训练完成后，模型保存在：
```
game_items_detection/models/train/
├── weights/
│   ├── best.pt    # 最佳模型
│   └── last.pt    # 最后一轮模型
├── results.png    # 训练曲线图
└── confusion_matrix.png  # 混淆矩阵
```

---

## 🎮 使用模型

### 方法1: 快速测试

```bash
python test_model.py
```

### 方法2: 预测单张图片

```bash
python predict.py --image screenshot.png
```

### 方法3: 批量预测

```bash
python predict.py --dir images_folder/
```

### 方法4: 调整置信度

```bash
python predict.py --image test.jpg --conf 0.5
```

### 方法5: 在代码中使用

```python
from predict import ModelPredictor

# 加载模型
predictor = ModelPredictor('game_items_detection/models/train/weights/best.pt')

# 预测图片
results = predictor.predict_image('screenshot.png')

# 获取检测结果
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        
        print(f"检测到: {class_name}")
        print(f"  置信度: {confidence:.2%}")
        print(f"  位置: {bbox}")
```

---

## ❓ 常见问题

### Q1: 标注时物品太小怎么办？
**A:** 
- 使用LabelImg的缩放功能（滚轮或+/-键）
- 确保标注框尽可能紧贴物品边缘
- 如果物品确实很小，考虑使用更大的训练图片尺寸

### Q2: 训练时显存不足怎么办？
**A:** 
```python
# 在 train_model.py 中调整这些参数：
trainer.train(
    batch_size=8,     # 减小批次大小
    image_size=416,   # 减小图片尺寸
)

# 或者使用更小的模型
trainer = ModelTrainer(model_size="n")
```

### Q3: 训练速度太慢怎么办？
**A:** 
- 确保使用GPU训练（检查CUDA是否可用）
- 使用更小的模型（YOLOv8n）
- 减少训练轮数
- 减少数据增强数量

### Q4: 模型精度不够怎么办？
**A:** 
- 增加数据增强数量（每张图片生成更多版本）
- 使用更大的模型（YOLOv8m或YOLOv8l）
- 增加训练轮数
- 检查标注质量，确保标注准确
- 收集更多不同场景的图片

### Q5: 类别名称如何自定义？
**A:** 
编辑 `yolov8_training_project.py`：
```python
class_names = [
    "帽子_棕色",
    "帽子_紫色",
    "太阳镜_白色",
    # 根据你的实际物品命名
]
```

### Q6: 如何只标注部分类别？
**A:** 
在标注时，只标注你关心的物品类别。训练时模型只会学习被标注的类别。

### Q7: 预测结果不准确怎么办？
**A:** 
- 调整置信度阈值：`--conf 0.3`（降低）或 `--conf 0.6`（提高）
- 检查训练集中是否包含类似场景的图片
- 增加数据增强来模拟真实场景

### Q8: 如何导出模型到其他格式？
**A:** 
```python
from ultralytics import YOLO

model = YOLO('game_items_detection/models/train/weights/best.pt')

# 导出为ONNX
model.export(format='onnx')

# 导出为TensorRT（需要GPU）
model.export(format='engine')

# 导出为CoreML（Mac）
model.export(format='coreml')
```

---

## 📈 训练技巧

### 1. 数据质量 > 数据数量
- 确保标注准确
- 图片清晰度要好
- 物品在图片中要完整

### 2. 增加数据多样性
- 不同光照条件
- 不同角度
- 不同背景

### 3. 合理设置训练参数
- 小数据集：epochs=100-200
- 大数据集：epochs=50-100
- patience=50（防止过拟合）

### 4. 监控训练过程
- 查看 `results.png` 了解训练趋势
- 如果验证损失不再下降，可以提前停止
- 关注 mAP50 指标

---

## 🛠️ 项目文件说明

| 文件 | 功能 |
|------|------|
| `yolov8_training_project.py` | 创建项目结构 |
| `augment_data.py` | 数据增强 |
| `prepare_dataset.py` | 准备训练数据集 |
| `train_model.py` | 训练模型 |
| `predict.py` | 使用模型预测 |
| `test_model.py` | 快速测试模型 |
| `README.md` | 使用说明（本文档） |

---

## 📞 获取帮助

如果遇到问题：
1. 检查错误信息
2. 查看本文档的"常见问题"部分
3. 确保所有依赖都正确安装
4. 检查数据格式是否正确

---

## 📝 更新日志

- v1.0: 初始版本，完整的训练流程
- 支持YOLOv8所有模型（n/s/m/l/x）
- 自动数据增强
- 完整的预测脚本

---

**祝你训练成功！🎉**
