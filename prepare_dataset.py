"""
准备训练数据集
将增强后的数据划分为训练集和验证集
"""

import shutil
from pathlib import Path
import random

class DatasetPreparer:
    def __init__(self,
                 augmented_dir="game_items_detection/augmented",
                 dataset_dir="game_items_detection/dataset",
                 train_ratio=0.8):
        
        self.augmented_dir = Path(augmented_dir)
        self.dataset_dir = Path(dataset_dir)
        self.train_ratio = train_ratio
        
        self.train_images_dir = self.dataset_dir / "images" / "train"
        self.train_labels_dir = self.dataset_dir / "labels" / "train"
        self.val_images_dir = self.dataset_dir / "images" / "val"
        self.val_labels_dir = self.dataset_dir / "labels" / "val"
    
    def prepare_dataset(self):
        """准备数据集"""
        print("开始准备训练数据集...")
        
        # 清空目标目录
        for dir_path in [self.train_images_dir, self.train_labels_dir,
                        self.val_images_dir, self.val_labels_dir]:
            if dir_path.exists():
                shutil.rmtree(dir_path)
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 获取所有增强后的图片
        image_files = list(self.augmented_dir.glob("*.jpg")) + \
                     list(self.augmented_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print("❌ 未找到增强后的图片！")
            print(f"请先运行 augment_data.py")
            return
        
        # 打乱顺序
        random.shuffle(image_files)
        
        # 划分训练集和验证集
        train_count = int(len(image_files) * self.train_ratio)
        train_files = image_files[:train_count]
        val_files = image_files[train_count:]
        
        print(f"总数据: {len(image_files)} 张")
        print(f"训练集: {len(train_files)} 张 ({self.train_ratio*100:.0f}%)")
        print(f"验证集: {len(val_files)} 张 ({(1-self.train_ratio)*100:.0f}%)\n")
        
        # 复制训练集
        print("复制训练集...")
        self._copy_files(train_files, self.train_images_dir, self.train_labels_dir)
        
        # 复制验证集
        print("复制验证集...")
        self._copy_files(val_files, self.val_images_dir, self.val_labels_dir)
        
        print(f"\n{'='*60}")
        print("✅ 数据集准备完成！")
        print(f"训练集: {self.train_images_dir}")
        print(f"验证集: {self.val_images_dir}")
        print(f"{'='*60}\n")
    
    def _copy_files(self, image_files, target_images_dir, target_labels_dir):
        """复制图片和标注文件"""
        for image_path in image_files:
            label_path = self.augmented_dir / f"{image_path.stem}.txt"
            
            # 复制图片
            shutil.copy2(image_path, target_images_dir / image_path.name)
            
            # 复制标注（如果存在）
            if label_path.exists():
                shutil.copy2(label_path, target_labels_dir / label_path.name)
    
    def check_dataset(self):
        """检查数据集完整性"""
        print("\n检查数据集完整性...")
        
        issues = []
        
        # 检查训练集
        train_images = list(self.train_images_dir.glob("*.*"))
        train_labels = list(self.train_labels_dir.glob("*.txt"))
        
        print(f"训练集图片: {len(train_images)} 张")
        print(f"训练集标注: {len(train_labels)} 个")
        
        if len(train_images) != len(train_labels):
            issues.append(f"训练集图片和标注数量不匹配！")
        
        # 检查验证集
        val_images = list(self.val_images_dir.glob("*.*"))
        val_labels = list(self.val_labels_dir.glob("*.txt"))
        
        print(f"验证集图片: {len(val_images)} 张")
        print(f"验证集标注: {len(val_labels)} 个")
        
        if len(val_images) != len(val_labels):
            issues.append(f"验证集图片和标注数量不匹配！")
        
        # 检查标注文件内容
        print("\n检查标注文件...")
        empty_labels = 0
        for label_path in train_labels + val_labels:
            with open(label_path, 'r') as f:
                if len(f.read().strip()) == 0:
                    empty_labels += 1
        
        if empty_labels > 0:
            issues.append(f"发现 {empty_labels} 个空标注文件！")
        
        if issues:
            print("\n⚠️  发现问题:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("\n✅ 数据集检查通过！")
        
        return len(issues) == 0

def main():
    preparer = DatasetPreparer(train_ratio=0.8)
    preparer.prepare_dataset()
    preparer.check_dataset()
    
    print("\n📋 下一步:")
    print("运行 python train_model.py 开始训练模型")

if __name__ == "__main__":
    main()
