"""
快速测试训练好的模型
"""

from pathlib import Path
from predict import ModelPredictor

def test_model():
    """测试模型"""
    
    print("="*60)
    print("YOLOv8模型测试")
    print("="*60)
    
    # 查找模型
    model_path = Path('game_items_detection/models/train/weights/best.pt')
    
    if not model_path.exists():
        print("\n❌ 未找到训练好的模型！")
        print(f"期望位置: {model_path}")
        print("\n请先完成以下步骤:")
        print("1. 运行 python yolov8_training_project.py  # 创建项目结构")
        print("2. 标注数据（使用LabelImg或Roboflow）")
        print("3. 运行 python augment_data.py  # 数据增强")
        print("4. 运行 python prepare_dataset.py  # 准备数据集")
        print("5. 运行 python train_model.py  # 训练模型")
        return
    
    # 加载模型
    try:
        predictor = ModelPredictor(model_path)
        predictor.show_model_info()
    except Exception as e:
        print(f"❌ 加载模型失败: {str(e)}")
        return
    
    # 查找测试图片
    test_images = []
    
    # 检查是否有验证集图片
    val_dir = Path('game_items_detection/dataset/images/val')
    if val_dir.exists():
        test_images.extend(list(val_dir.glob("*.jpg"))[:5])
        test_images.extend(list(val_dir.glob("*.png"))[:5])
    
    # 检查是否有原始标注图片
    if len(test_images) == 0:
        labeled_dir = Path('game_items_detection/labeled_images')
        if labeled_dir.exists():
            test_images.extend(list(labeled_dir.glob("*.jpg"))[:5])
            test_images.extend(list(labeled_dir.glob("*.png"))[:5])
    
    if len(test_images) == 0:
        print("\n❌ 未找到测试图片！")
        print("请在以下位置放置测试图片:")
        print("  - game_items_detection/dataset/images/val/")
        print("  - game_items_detection/labeled_images/")
        return
    
    # 测试预测
    print(f"\n找到 {len(test_images)} 张测试图片")
    print("开始测试...\n")
    
    for i, image_path in enumerate(test_images[:3], 1):
        print(f"\n{'='*60}")
        print(f"测试图片 {i}/{min(3, len(test_images))}")
        print(f"{'='*60}")
        
        predictor.predict_image(
            image_path,
            conf_threshold=0.25,
            save=True
        )
    
    print(f"\n{'='*60}")
    print("✅ 测试完成！")
    print(f"{'='*60}")
    print("\n查看预测结果:")
    print("  predictions/exp/")
    
    # 显示如何使用
    print("\n" + "="*60)
    print("如何使用训练好的模型")
    print("="*60)
    print("\n1. 预测单张图片:")
    print(f"   python predict.py --image 你的图片.jpg")
    
    print("\n2. 批量预测:")
    print(f"   python predict.py --dir 图片目录/")
    
    print("\n3. 调整置信度阈值:")
    print(f"   python predict.py --image 图片.jpg --conf 0.5")
    
    print("\n4. 在Python代码中使用:")
    print("""
from predict import ModelPredictor

# 加载模型
predictor = ModelPredictor('game_items_detection/models/train/weights/best.pt')

# 预测图片
results = predictor.predict_image('test.jpg')

# 获取检测结果
for result in results:
    for box in result.boxes:
        class_name = result.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        print(f"检测到: {class_name}, 置信度: {confidence:.2%}")
""")

if __name__ == "__main__":
    test_model()
