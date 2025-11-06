"""
工具脚本集合
1. 可视化标注数据
2. 批量更新类别名称
3. 检查数据质量
"""

import cv2
import numpy as np
from pathlib import Path
import yaml

class AnnotationTools:
    def __init__(self, project_dir="game_items_detection"):
        self.project_dir = Path(project_dir)
        self.config_file = self.project_dir / "data.yaml"
    
    def visualize_annotations(self, images_dir, labels_dir, output_dir="visualizations"):
        """
        可视化标注数据
        将标注框画在图片上以检查标注质量
        """
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # 读取类别名称
        class_names = self._load_class_names()
        
        # 颜色列表
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 0), (0, 128, 0), (0, 0, 128)
        ]
        
        # 获取所有图片
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print(f"❌ 未找到图片: {images_dir}")
            return
        
        print(f"开始可视化 {len(image_files)} 张图片...")
        
        for image_path in image_files:
            label_path = labels_dir / f"{image_path.stem}.txt"
            
            if not label_path.exists():
                print(f"⚠️  缺少标注: {image_path.name}")
                continue
            
            # 读取图片
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            
            h, w = image.shape[:2]
            
            # 读取标注
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    
                    # 转换为像素坐标
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    # 画框
                    color = colors[class_id % len(colors)]
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    
                    # 添加类别标签
                    label = class_names.get(class_id, f"Class {class_id}")
                    cv2.putText(image, label, (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 保存可视化结果
            output_path = output_dir / f"{image_path.stem}_vis.jpg"
            cv2.imwrite(str(output_path), image)
        
        print(f"✅ 可视化完成！保存在: {output_dir}")
    
    def update_class_names(self, new_class_names):
        """
        更新类别名称
        
        参数:
            new_class_names: 字典或列表
                字典格式: {0: "name1", 1: "name2", ...}
                列表格式: ["name1", "name2", ...]
        """
        if isinstance(new_class_names, list):
            new_class_names = {i: name for i, name in enumerate(new_class_names)}
        
        # 读取现有配置
        if self.config_file.exists():
            with open(self.config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        else:
            config = {
                'path': str(self.project_dir / "dataset"),
                'train': 'images/train',
                'val': 'images/val',
            }
        
        # 更新类别
        config['nc'] = len(new_class_names)
        config['names'] = new_class_names
        
        # 保存配置
        with open(self.config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, sort_keys=False)
        
        print(f"✅ 类别名称已更新到: {self.config_file}")
        print(f"类别数量: {config['nc']}")
        for class_id, name in new_class_names.items():
            print(f"  {class_id}: {name}")
    
    def check_data_quality(self, images_dir, labels_dir):
        """
        检查数据质量
        - 检查图片和标注是否匹配
        - 检查标注格式是否正确
        - 统计每个类别的数量
        """
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)
        
        print("\n" + "="*60)
        print("数据质量检查")
        print("="*60)
        
        # 获取所有图片和标注
        image_files = set(p.stem for p in images_dir.glob("*.jpg")) | \
                     set(p.stem for p in images_dir.glob("*.png"))
        label_files = set(p.stem for p in labels_dir.glob("*.txt"))
        
        print(f"\n📊 文件统计:")
        print(f"  图片数量: {len(image_files)}")
        print(f"  标注数量: {len(label_files)}")
        
        # 检查缺失
        missing_labels = image_files - label_files
        missing_images = label_files - image_files
        
        if missing_labels:
            print(f"\n⚠️  缺少标注的图片 ({len(missing_labels)} 个):")
            for name in list(missing_labels)[:5]:
                print(f"    - {name}")
            if len(missing_labels) > 5:
                print(f"    ... 还有 {len(missing_labels)-5} 个")
        
        if missing_images:
            print(f"\n⚠️  缺少图片的标注 ({len(missing_images)} 个):")
            for name in list(missing_images)[:5]:
                print(f"    - {name}")
            if len(missing_images) > 5:
                print(f"    ... 还有 {len(missing_images)-5} 个")
        
        # 检查标注格式和统计类别
        class_counts = {}
        empty_labels = []
        invalid_labels = []
        total_objects = 0
        
        for label_file in labels_dir.glob("*.txt"):
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                if len(lines) == 0:
                    empty_labels.append(label_file.stem)
                    continue
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        invalid_labels.append(label_file.stem)
                        continue
                    
                    class_id = int(parts[0])
                    class_counts[class_id] = class_counts.get(class_id, 0) + 1
                    total_objects += 1
                    
            except Exception as e:
                invalid_labels.append(f"{label_file.stem} (error: {str(e)})")
        
        print(f"\n📈 标注统计:")
        print(f"  总物品数: {total_objects}")
        print(f"  类别数量: {len(class_counts)}")
        
        if empty_labels:
            print(f"\n⚠️  空标注文件 ({len(empty_labels)} 个):")
            for name in empty_labels[:5]:
                print(f"    - {name}")
        
        if invalid_labels:
            print(f"\n❌ 格式错误的标注 ({len(invalid_labels)} 个):")
            for name in invalid_labels[:5]:
                print(f"    - {name}")
        
        # 类别分布
        if class_counts:
            print(f"\n📊 类别分布:")
            class_names = self._load_class_names()
            for class_id in sorted(class_counts.keys()):
                count = class_counts[class_id]
                name = class_names.get(class_id, f"Class {class_id}")
                print(f"  {class_id} ({name}): {count} 个")
        
        # 质量评分
        score = 100
        if missing_labels:
            score -= min(20, len(missing_labels) * 2)
        if missing_images:
            score -= min(10, len(missing_images))
        if empty_labels:
            score -= min(20, len(empty_labels) * 2)
        if invalid_labels:
            score -= min(30, len(invalid_labels) * 3)
        
        print(f"\n🎯 数据质量评分: {max(0, score)}/100")
        
        if score >= 90:
            print("✅ 数据质量优秀！")
        elif score >= 70:
            print("⚠️  数据质量良好，但有一些问题需要修复")
        else:
            print("❌ 数据质量较差，请检查并修复问题")
        
        print("="*60 + "\n")
    
    def _load_class_names(self):
        """加载类别名称"""
        if self.config_file.exists():
            with open(self.config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                return config.get('names', {})
        return {}

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv8工具集')
    parser.add_argument('--action', type=str, required=True,
                       choices=['visualize', 'update_names', 'check_quality'],
                       help='操作类型')
    parser.add_argument('--images', type=str,
                       default='game_items_detection/labeled_images',
                       help='图片目录')
    parser.add_argument('--labels', type=str,
                       default='game_items_detection/labeled_labels',
                       help='标注目录')
    
    args = parser.parse_args()
    
    tools = AnnotationTools()
    
    if args.action == 'visualize':
        print("可视化标注数据...")
        tools.visualize_annotations(args.images, args.labels)
        
    elif args.action == 'check_quality':
        tools.check_data_quality(args.images, args.labels)
        
    elif args.action == 'update_names':
        print("\n请输入类别名称（每行一个，按Ctrl+D结束）:")
        print("示例:")
        print("  帽子_棕色")
        print("  帽子_紫色")
        print("  太阳镜_白色")
        print()
        
        class_names = []
        try:
            while True:
                line = input()
                if line.strip():
                    class_names.append(line.strip())
        except EOFError:
            pass
        
        if class_names:
            tools.update_class_names(class_names)
        else:
            print("❌ 未输入任何类别名称")

if __name__ == "__main__":
    # 如果没有命令行参数，显示使用示例
    import sys
    if len(sys.argv) == 1:
        print("="*60)
        print("YOLOv8工具集")
        print("="*60)
        print("\n使用方法:")
        print("\n1. 可视化标注数据:")
        print("   python tools.py --action visualize")
        print("   python tools.py --action visualize --images 图片目录 --labels 标注目录")
        
        print("\n2. 检查数据质量:")
        print("   python tools.py --action check_quality")
        
        print("\n3. 更新类别名称:")
        print("   python tools.py --action update_names")
        
        print("\n或者在Python代码中使用:")
        print("""
from tools import AnnotationTools

tools = AnnotationTools()

# 可视化
tools.visualize_annotations('images/', 'labels/')

# 检查质量
tools.check_data_quality('images/', 'labels/')

# 更新类别名称
tools.update_class_names(['帽子', '太阳镜', '面具'])
""")
    else:
        main()
