"""
使用训练好的模型进行预测
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
import argparse

class ModelPredictor:
    def __init__(self, model_path):
        """
        初始化预测器
        
        参数:
            model_path: 训练好的模型路径
        """
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        print(f"加载模型: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        print("✅ 模型加载成功！")
    
    def predict_image(self, image_path, conf_threshold=0.25, save=True):
        """
        预测单张图片
        
        参数:
            image_path: 图片路径
            conf_threshold: 置信度阈值
            save: 是否保存结果
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            print(f"❌ 图片不存在: {image_path}")
            return None
        
        print(f"\n预测图片: {image_path}")
        
        # 执行预测
        results = self.model.predict(
            source=str(image_path),
            conf=conf_threshold,
            save=save,
            project='predictions',
            name='exp',
            exist_ok=True
        )
        
        # 显示结果
        result = results[0]
        print(f"\n检测结果:")
        print(f"  检测到 {len(result.boxes)} 个物品")
        
        if len(result.boxes) > 0:
            print(f"\n详细信息:")
            for i, box in enumerate(result.boxes):
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                
                print(f"  {i+1}. {class_name}")
                print(f"     置信度: {confidence:.2%}")
                print(f"     位置: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
        
        if save:
            save_dir = Path('predictions/exp')
            print(f"\n✅ 结果已保存到: {save_dir}")
        
        return results
    
    def predict_batch(self, image_dir, conf_threshold=0.25):
        """
        批量预测目录中的所有图片
        
        参数:
            image_dir: 图片目录
            conf_threshold: 置信度阈值
        """
        image_dir = Path(image_dir)
        
        if not image_dir.exists():
            print(f"❌ 目录不存在: {image_dir}")
            return
        
        # 获取所有图片
        image_files = list(image_dir.glob("*.jpg")) + \
                     list(image_dir.glob("*.png")) + \
                     list(image_dir.glob("*.jpeg"))
        
        if len(image_files) == 0:
            print(f"❌ 目录中没有图片: {image_dir}")
            return
        
        print(f"找到 {len(image_files)} 张图片")
        print("开始批量预测...\n")
        
        # 批量预测
        results = self.model.predict(
            source=str(image_dir),
            conf=conf_threshold,
            save=True,
            project='predictions',
            name='batch',
            exist_ok=True
        )
        
        # 统计结果
        total_detections = sum(len(r.boxes) for r in results)
        print(f"\n批量预测完成！")
        print(f"  处理图片: {len(results)} 张")
        print(f"  检测物品: {total_detections} 个")
        print(f"  结果保存: predictions/batch/")
        
        return results
    
    def predict_video(self, video_path, conf_threshold=0.25):
        """
        预测视频
        
        参数:
            video_path: 视频路径
            conf_threshold: 置信度阈值
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            print(f"❌ 视频不存在: {video_path}")
            return
        
        print(f"预测视频: {video_path}")
        
        results = self.model.predict(
            source=str(video_path),
            conf=conf_threshold,
            save=True,
            project='predictions',
            name='video',
            exist_ok=True
        )
        
        print(f"✅ 视频预测完成！结果保存: predictions/video/")
        return results
    
    def show_model_info(self):
        """显示模型信息"""
        print("\n" + "="*60)
        print("模型信息")
        print("="*60)
        print(f"模型路径: {self.model_path}")
        print(f"类别数量: {len(self.model.names)}")
        print(f"\n类别列表:")
        for class_id, class_name in self.model.names.items():
            print(f"  {class_id}: {class_name}")
        print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description='YOLOv8模型预测')
    parser.add_argument('--model', type=str, 
                       default='game_items_detection/models/train/weights/best.pt',
                       help='模型路径')
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--dir', type=str, help='图片目录路径')
    parser.add_argument('--video', type=str, help='视频路径')
    parser.add_argument('--conf', type=float, default=0.25, 
                       help='置信度阈值 (默认: 0.25)')
    
    args = parser.parse_args()
    
    # 检查模型是否存在
    if not Path(args.model).exists():
        print(f"❌ 模型不存在: {args.model}")
        print("\n可用的模型:")
        models_dir = Path('game_items_detection/models')
        if models_dir.exists():
            for model_file in models_dir.rglob("*.pt"):
                print(f"  {model_file}")
        else:
            print("  未找到任何模型")
            print("  请先运行 train_model.py 训练模型")
        return
    
    # 创建预测器
    try:
        predictor = ModelPredictor(args.model)
        predictor.show_model_info()
    except Exception as e:
        print(f"❌ 加载模型失败: {str(e)}")
        return
    
    # 执行预测
    if args.image:
        predictor.predict_image(args.image, conf_threshold=args.conf)
    elif args.dir:
        predictor.predict_batch(args.dir, conf_threshold=args.conf)
    elif args.video:
        predictor.predict_video(args.video, conf_threshold=args.conf)
    else:
        print("请指定要预测的内容:")
        print("  预测单张图片: python predict.py --image path/to/image.jpg")
        print("  预测目录: python predict.py --dir path/to/images/")
        print("  预测视频: python predict.py --video path/to/video.mp4")

if __name__ == "__main__":
    main()
