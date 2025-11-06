"""
YOLOv8 游戏物品识别训练完整流程
适用于：每个物品只有一张图片的情况
"""

import os
import shutil
import yaml
from pathlib import Path

class YOLOv8TrainingSetup:
    def __init__(self, project_name="game_items_detection"):
        self.project_name = project_name
        self.base_dir = Path(project_name)
        self.setup_directories()
    
    def setup_directories(self):
        """创建项目目录结构"""
        dirs = [
            self.base_dir / "original_images",  # 原始单个物品图片
            self.base_dir / "labeled_images",   # 标注后的图片
            self.base_dir / "labeled_labels",   # 标注文件
            self.base_dir / "augmented",        # 增强后的数据
            self.base_dir / "dataset" / "images" / "train",
            self.base_dir / "dataset" / "images" / "val",
            self.base_dir / "dataset" / "labels" / "train",
            self.base_dir / "dataset" / "labels" / "val",
            self.base_dir / "models",           # 训练好的模型
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ 项目目录创建完成: {self.base_dir}")
        print("\n📁 目录结构:")
        print(f"  - original_images/    # 放置你的单个物品图片（带编码命名）")
        print(f"  - labeled_images/     # 标注工具使用的图片")
        print(f"  - labeled_labels/     # 标注生成的txt文件")
        print(f"  - augmented/          # 数据增强后的图片和标签")
        print(f"  - dataset/            # 最终训练数据集")
        print(f"  - models/             # 训练完成的模型")
    
    def create_config_file(self, class_names):
        """创建训练配置文件"""
        config = {
            'path': str(self.base_dir / "dataset"),
            'train': 'images/train',
            'val': 'images/val',
            'nc': len(class_names),
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        config_path = self.base_dir / "data.yaml"
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, sort_keys=False)
        
        print(f"\n✅ 配置文件创建完成: {config_path}")
        return config_path
    
    def print_next_steps(self):
        """打印下一步操作指南"""
        print("\n" + "="*60)
        print("📋 接下来的步骤：")
        print("="*60)
        print("\n【步骤1】准备物品图片")
        print(f"  将所有单个物品图片放入: {self.base_dir}/original_images/")
        print("  图片命名示例: item_001.png, item_002.png, ...")
        
        print("\n【步骤2】标注数据")
        print("  方法A - 使用LabelImg（推荐新手）:")
        print("    1. pip install labelImg")
        print("    2. labelImg")
        print("    3. 打开图片目录，选择YOLO格式")
        print("    4. 画框标注每个物品")
        
        print("\n  方法B - 使用Roboflow（推荐，在线工具）:")
        print("    1. 访问 https://roboflow.com")
        print("    2. 上传图片并在线标注")
        print("    3. 导出YOLO格式数据")
        
        print("\n【步骤3】运行数据增强")
        print("  python augment_data.py")
        
        print("\n【步骤4】开始训练")
        print("  python train_model.py")
        
        print("\n" + "="*60)

def main():
    # 创建项目
    setup = YOLOv8TrainingSetup("game_items_detection")
    
    # 示例：创建配置文件（根据你的物品数量修改）
    class_names = [
        f"item_{i:03d}" for i in range(1, 23)  # 假设有22个物品
    ]
    
    setup.create_config_file(class_names)
    setup.print_next_steps()

if __name__ == "__main__":
    main()
