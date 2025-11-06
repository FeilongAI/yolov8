"""
数据增强脚本
将标注好的图片进行增强，生成更多训练样本
"""

import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import shutil
import random

class DataAugmenter:
    def __init__(self, 
                 labeled_images_dir="game_items_detection/labeled_images",
                 labeled_labels_dir="game_items_detection/labeled_labels",
                 output_dir="game_items_detection/augmented",
                 augmentations_per_image=20):
        
        self.labeled_images_dir = Path(labeled_images_dir)
        self.labeled_labels_dir = Path(labeled_labels_dir)
        self.output_dir = Path(output_dir)
        self.augmentations_per_image = augmentations_per_image
        
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 定义增强策略
        self.transform = A.Compose([
            # 亮度和对比度
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.8
            ),
            # 色调、饱和度、明度
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.8
            ),
            # 旋转
            A.Rotate(limit=15, p=0.7),
            # 翻转
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            # 模糊
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.3),
            # 噪声
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.ISONoise(p=1.0),
            ], p=0.3),
            # 缩放
            A.RandomScale(scale_limit=0.2, p=0.5),
            # 透视变换
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            # JPEG压缩
            A.ImageCompression(quality_lower=85, quality_upper=100, p=0.3),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.3  # 保留至少30%可见的框
        ))
    
    def read_yolo_label(self, label_path):
        """读取YOLO格式标注文件"""
        bboxes = []
        class_labels = []
        
        if not label_path.exists():
            return bboxes, class_labels
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_labels.append(int(parts[0]))
                    bboxes.append([float(x) for x in parts[1:5]])
        
        return bboxes, class_labels
    
    def write_yolo_label(self, label_path, bboxes, class_labels):
        """写入YOLO格式标注文件"""
        with open(label_path, 'w') as f:
            for cls, bbox in zip(class_labels, bboxes):
                # 确保坐标在[0, 1]范围内
                x, y, w, h = bbox
                x = max(0.0, min(1.0, x))
                y = max(0.0, min(1.0, y))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    
    def augment_single_image(self, image_path, label_path):
        """对单张图片进行增强"""
        # 读取图片
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"⚠️  无法读取图片: {image_path}")
            return 0
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 读取标注
        bboxes, class_labels = self.read_yolo_label(label_path)
        
        if len(bboxes) == 0:
            print(f"⚠️  没有标注框: {label_path}")
            return 0
        
        # 生成增强样本
        image_name = image_path.stem
        success_count = 0
        
        for i in range(self.augmentations_per_image):
            try:
                # 应用增强
                transformed = self.transform(
                    image=image,
                    bboxes=bboxes,
                    class_labels=class_labels
                )
                
                # 检查是否还有有效的框
                if len(transformed['bboxes']) == 0:
                    continue
                
                # 保存增强后的图片
                aug_image = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
                output_image_path = self.output_dir / f"{image_name}_aug_{i:03d}.jpg"
                cv2.imwrite(str(output_image_path), aug_image)
                
                # 保存对应的标注
                output_label_path = self.output_dir / f"{image_name}_aug_{i:03d}.txt"
                self.write_yolo_label(
                    output_label_path,
                    transformed['bboxes'],
                    transformed['class_labels']
                )
                
                success_count += 1
                
            except Exception as e:
                print(f"⚠️  增强失败 {image_name} 第{i}次: {str(e)}")
                continue
        
        return success_count
    
    def augment_all(self):
        """对所有标注图片进行增强"""
        print("开始数据增强...")
        print(f"输入目录: {self.labeled_images_dir}")
        print(f"输出目录: {self.output_dir}")
        print(f"每张图片生成: {self.augmentations_per_image} 个增强样本\n")
        
        # 获取所有图片
        image_files = list(self.labeled_images_dir.glob("*.jpg")) + \
                     list(self.labeled_images_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print("❌ 未找到图片文件！")
            print(f"请确保图片放在: {self.labeled_images_dir}")
            return
        
        total_augmented = 0
        
        for idx, image_path in enumerate(image_files, 1):
            label_path = self.labeled_labels_dir / f"{image_path.stem}.txt"
            
            print(f"[{idx}/{len(image_files)}] 处理: {image_path.name}")
            
            count = self.augment_single_image(image_path, label_path)
            total_augmented += count
            
            print(f"  ✅ 生成 {count} 个增强样本")
        
        print(f"\n{'='*60}")
        print(f"✅ 数据增强完成！")
        print(f"   原始图片: {len(image_files)} 张")
        print(f"   生成增强图片: {total_augmented} 张")
        print(f"   保存位置: {self.output_dir}")
        print(f"{'='*60}\n")

def main():
    # 检查是否安装了albumentations
    try:
        import albumentations
    except ImportError:
        print("❌ 缺少albumentations库！")
        print("请安装: pip install albumentations")
        return
    
    # 创建增强器并执行
    augmenter = DataAugmenter(
        augmentations_per_image=20  # 每张图片生成20个增强版本
    )
    augmenter.augment_all()
    
    print("\n📋 下一步:")
    print("运行 python prepare_dataset.py 来准备训练数据集")

if __name__ == "__main__":
    main()
