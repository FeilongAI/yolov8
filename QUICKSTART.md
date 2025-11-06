# YOLOv8训练 - 快速开始

## 🚀 最简单的使用方式

### 方法1: 使用交互式菜单（推荐新手）

```bash
python run.py
```

这会显示一个菜单，引导你完成所有步骤。

---

## 📋 完整流程（5步）

### 1. 安装依赖

```bash
pip install ultralytics albumentations opencv-python pyyaml
```

### 2. 创建项目

```bash
python yolov8_training_project.py
```

### 3. 准备和标注数据

**放置图片：**
- 将单个物品图片放入：`game_items_detection/original_images/`

**标注数据（选择一种方法）：**

**方法A - LabelImg（桌面工具）：**
```bash
pip install labelImg
labelImg
```
1. 打开 `game_items_detection/original_images/`
2. 保存到 `game_items_detection/labeled_labels/`
3. 选择YOLO格式
4. 按W键画框，标记物品

**方法B - Roboflow（在线工具，更简单）：**
1. 访问 https://roboflow.com
2. 上传图片并在线标注
3. 导出YOLO v8格式
4. 解压到相应目录

**标注完成后：**
- 图片应该在：`game_items_detection/labeled_images/`
- 标注应该在：`game_items_detection/labeled_labels/`

### 4. 数据增强

```bash
python augment_data.py
```

这会为每张图片生成20个增强版本。

### 5. 准备数据集

```bash
python prepare_dataset.py
```

### 6. 训练模型

```bash
python train_model.py
```

训练可能需要30分钟到几小时，取决于：
- 数据量
- GPU性能
- 模型大小

### 7. 测试模型

```bash
python test_model.py
```

---

## 🎮 使用模型预测

```bash
# 预测单张图片
python predict.py --image screenshot.png

# 批量预测
python predict.py --dir images_folder/

# 调整置信度
python predict.py --image test.jpg --conf 0.5
```

---

## 🛠️ 工具脚本

```bash
# 可视化标注（检查标注质量）
python tools.py --action visualize

# 检查数据质量
python tools.py --action check_quality

# 更新类别名称
python tools.py --action update_names
```

---

## 📁 项目结构

```
yolov8_training/
├── run.py                          # 交互式菜单（推荐使用）
├── yolov8_training_project.py      # 创建项目结构
├── augment_data.py                 # 数据增强
├── prepare_dataset.py              # 准备数据集
├── train_model.py                  # 训练模型
├── predict.py                      # 预测脚本
├── test_model.py                   # 测试脚本
├── tools.py                        # 工具集
└── README.md                       # 详细文档

game_items_detection/              # 项目目录（自动创建）
├── original_images/               # 原始单物品图片
├── labeled_images/                # 标注用图片
├── labeled_labels/                # 标注文件
├── augmented/                     # 增强数据
├── dataset/                       # 训练数据集
├── models/                        # 训练模型
└── data.yaml                      # 配置文件
```

---

## ⚡ 常见问题速查

### Q: 显存不足怎么办？
```python
# 编辑 train_model.py，减小batch_size
trainer.train(batch_size=8)  # 改为8或更小
```

### Q: 训练太慢怎么办？
```python
# 使用更小的模型
trainer = ModelTrainer(model_size="n")  # nano最快
```

### Q: 如何提高精度？
1. 确保标注准确
2. 增加数据增强数量（改为30-50个）
3. 使用更大的模型（"m"或"l"）
4. 增加训练轮数

### Q: 预测不准确怎么办？
```bash
# 调整置信度阈值
python predict.py --image test.jpg --conf 0.3  # 降低阈值
```

---

## 📞 需要帮助？

1. 查看详细文档：`README.md`
2. 使用交互式菜单：`python run.py`
3. 检查数据质量：`python tools.py --action check_quality`

---

## 🎯 推荐工作流程

```
1. python run.py                    # 打开菜单
2. 选择 "1" 创建项目
3. 使用LabelImg或Roboflow标注数据
4. 返回菜单，选择 "2" 可视化检查
5. 选择 "3" 检查数据质量
6. 选择 "5" 数据增强
7. 选择 "6" 准备数据集
8. 选择 "7" 训练模型（耐心等待）
9. 选择 "8" 测试模型
10. 选择 "9" 预测新图片
```

---

**祝训练成功！🎉**
