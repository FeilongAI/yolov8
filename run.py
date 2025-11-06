"""
YOLOv8训练流程一键运行脚本
提供交互式菜单，引导用户完成整个训练流程
"""

import os
import sys
from pathlib import Path

class TrainingPipeline:
    def __init__(self):
        self.project_dir = Path("game_items_detection")
    
    def print_menu(self):
        """显示主菜单"""
        print("\n" + "="*60)
        print("YOLOv8游戏物品识别训练流程")
        print("="*60)
        print("\n请选择操作:")
        print("  1. 创建项目结构")
        print("  2. 可视化标注数据（检查标注质量）")
        print("  3. 检查数据质量")
        print("  4. 更新类别名称")
        print("  5. 数据增强")
        print("  6. 准备训练数据集")
        print("  7. 训练模型")
        print("  8. 测试模型")
        print("  9. 预测新图片")
        print("  0. 退出")
        print("="*60)
    
    def check_dependencies(self):
        """检查依赖"""
        print("\n检查依赖...")
        
        missing = []
        
        try:
            import cv2
        except ImportError:
            missing.append("opencv-python")
        
        try:
            import yaml
        except ImportError:
            missing.append("pyyaml")
        
        try:
            import ultralytics
        except ImportError:
            missing.append("ultralytics")
        
        try:
            import albumentations
        except ImportError:
            missing.append("albumentations")
        
        if missing:
            print("❌ 缺少以下依赖:")
            for pkg in missing:
                print(f"  - {pkg}")
            print("\n请运行以下命令安装:")
            print(f"  pip install {' '.join(missing)}")
            return False
        
        print("✅ 所有依赖已安装")
        return True
    
    def step1_create_project(self):
        """步骤1: 创建项目结构"""
        print("\n" + "="*60)
        print("步骤1: 创建项目结构")
        print("="*60)
        
        if self.project_dir.exists():
            print(f"⚠️  项目目录已存在: {self.project_dir}")
            choice = input("是否重新创建？(y/n): ").lower()
            if choice != 'y':
                return
        
        os.system("python yolov8_training_project.py")
        
        print("\n✅ 项目结构创建完成！")
        print("\n下一步:")
        print("  1. 将单个物品图片放入: game_items_detection/original_images/")
        print("  2. 使用LabelImg或Roboflow标注数据")
        print("  3. 将标注好的图片放入: game_items_detection/labeled_images/")
        print("  4. 将标注文件放入: game_items_detection/labeled_labels/")
        
        input("\n按Enter键继续...")
    
    def step2_visualize(self):
        """步骤2: 可视化标注"""
        print("\n" + "="*60)
        print("步骤2: 可视化标注数据")
        print("="*60)
        
        labeled_images = self.project_dir / "labeled_images"
        labeled_labels = self.project_dir / "labeled_labels"
        
        if not labeled_images.exists() or not labeled_labels.exists():
            print("❌ 未找到标注数据！")
            print("请先完成数据标注，并将文件放入:")
            print(f"  - {labeled_images}")
            print(f"  - {labeled_labels}")
            input("\n按Enter键继续...")
            return
        
        os.system(f"python tools.py --action visualize")
        
        print("\n✅ 可视化完成！")
        print("请查看 visualizations/ 目录检查标注质量")
        
        input("\n按Enter键继续...")
    
    def step3_check_quality(self):
        """步骤3: 检查数据质量"""
        print("\n" + "="*60)
        print("步骤3: 检查数据质量")
        print("="*60)
        
        os.system("python tools.py --action check_quality")
        
        input("\n按Enter键继续...")
    
    def step4_update_names(self):
        """步骤4: 更新类别名称"""
        print("\n" + "="*60)
        print("步骤4: 更新类别名称")
        print("="*60)
        
        print("\n当前类别名称:")
        config_file = self.project_dir / "data.yaml"
        if config_file.exists():
            import yaml
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                for class_id, name in config.get('names', {}).items():
                    print(f"  {class_id}: {name}")
        
        print("\n是否要更新类别名称？")
        choice = input("(y/n): ").lower()
        
        if choice == 'y':
            os.system("python tools.py --action update_names")
        
        input("\n按Enter键继续...")
    
    def step5_augment(self):
        """步骤5: 数据增强"""
        print("\n" + "="*60)
        print("步骤5: 数据增强")
        print("="*60)
        
        labeled_images = self.project_dir / "labeled_images"
        labeled_labels = self.project_dir / "labeled_labels"
        
        if not labeled_images.exists() or not labeled_labels.exists():
            print("❌ 未找到标注数据！")
            input("\n按Enter键继续...")
            return
        
        # 检查图片数量
        image_count = len(list(labeled_images.glob("*.jpg"))) + \
                     len(list(labeled_images.glob("*.png")))
        
        if image_count == 0:
            print("❌ 未找到任何图片！")
            input("\n按Enter键继续...")
            return
        
        print(f"\n找到 {image_count} 张标注图片")
        print("默认每张图片生成20个增强版本")
        
        choice = input("\n是否开始数据增强？(y/n): ").lower()
        if choice == 'y':
            os.system("python augment_data.py")
        
        input("\n按Enter键继续...")
    
    def step6_prepare_dataset(self):
        """步骤6: 准备数据集"""
        print("\n" + "="*60)
        print("步骤6: 准备训练数据集")
        print("="*60)
        
        augmented_dir = self.project_dir / "augmented"
        
        if not augmented_dir.exists():
            print("❌ 未找到增强数据！")
            print("请先运行步骤5: 数据增强")
            input("\n按Enter键继续...")
            return
        
        aug_count = len(list(augmented_dir.glob("*.jpg"))) + \
                   len(list(augmented_dir.glob("*.png")))
        
        if aug_count == 0:
            print("❌ 增强数据为空！")
            input("\n按Enter键继续...")
            return
        
        print(f"\n找到 {aug_count} 张增强图片")
        print("将划分为训练集(80%)和验证集(20%)")
        
        choice = input("\n是否开始准备数据集？(y/n): ").lower()
        if choice == 'y':
            os.system("python prepare_dataset.py")
        
        input("\n按Enter键继续...")
    
    def step7_train(self):
        """步骤7: 训练模型"""
        print("\n" + "="*60)
        print("步骤7: 训练模型")
        print("="*60)
        
        train_dir = self.project_dir / "dataset" / "images" / "train"
        
        if not train_dir.exists():
            print("❌ 未找到训练数据集！")
            print("请先运行步骤6: 准备训练数据集")
            input("\n按Enter键继续...")
            return
        
        train_count = len(list(train_dir.glob("*")))
        print(f"\n训练集图片数量: {train_count}")
        
        if train_count < 10:
            print("⚠️  警告: 训练数据太少，可能无法训练出好的模型")
            print("建议至少有100张训练图片")
        
        print("\n训练配置:")
        print("  模型大小: YOLOv8n (可在train_model.py中修改)")
        print("  训练轮数: 200")
        print("  批次大小: 16")
        
        choice = input("\n是否开始训练？(y/n): ").lower()
        if choice == 'y':
            print("\n开始训练，这可能需要较长时间...")
            os.system("python train_model.py")
        
        input("\n按Enter键继续...")
    
    def step8_test(self):
        """步骤8: 测试模型"""
        print("\n" + "="*60)
        print("步骤8: 测试模型")
        print("="*60)
        
        model_path = self.project_dir / "models" / "train" / "weights" / "best.pt"
        
        if not model_path.exists():
            print("❌ 未找到训练好的模型！")
            print("请先运行步骤7: 训练模型")
            input("\n按Enter键继续...")
            return
        
        print(f"\n找到模型: {model_path}")
        
        choice = input("\n是否开始测试？(y/n): ").lower()
        if choice == 'y':
            os.system("python test_model.py")
        
        input("\n按Enter键继续...")
    
    def step9_predict(self):
        """步骤9: 预测新图片"""
        print("\n" + "="*60)
        print("步骤9: 预测新图片")
        print("="*60)
        
        model_path = self.project_dir / "models" / "train" / "weights" / "best.pt"
        
        if not model_path.exists():
            print("❌ 未找到训练好的模型！")
            input("\n按Enter键继续...")
            return
        
        print("\n请输入要预测的图片路径:")
        print("（留空使用默认测试图片）")
        image_path = input("图片路径: ").strip()
        
        if image_path:
            if not Path(image_path).exists():
                print(f"❌ 图片不存在: {image_path}")
                input("\n按Enter键继续...")
                return
            
            os.system(f"python predict.py --image \"{image_path}\"")
        else:
            os.system("python test_model.py")
        
        input("\n按Enter键继续...")
    
    def run(self):
        """运行主程序"""
        # 检查依赖
        if not self.check_dependencies():
            return
        
        while True:
            self.print_menu()
            
            choice = input("\n请选择操作 (0-9): ").strip()
            
            if choice == '0':
                print("\n再见！")
                break
            elif choice == '1':
                self.step1_create_project()
            elif choice == '2':
                self.step2_visualize()
            elif choice == '3':
                self.step3_check_quality()
            elif choice == '4':
                self.step4_update_names()
            elif choice == '5':
                self.step5_augment()
            elif choice == '6':
                self.step6_prepare_dataset()
            elif choice == '7':
                self.step7_train()
            elif choice == '8':
                self.step8_test()
            elif choice == '9':
                self.step9_predict()
            else:
                print("\n❌ 无效的选择，请输入0-9")
                input("\n按Enter键继续...")

def main():
    pipeline = TrainingPipeline()
    pipeline.run()

if __name__ == "__main__":
    main()
