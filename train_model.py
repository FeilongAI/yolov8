"""
YOLOv8模型训练脚本
"""

from ultralytics import YOLO
from pathlib import Path
import torch

class ModelTrainer:
    def __init__(self,
                 config_file="game_items_detection/data.yaml",
                 model_size="n",  # n, s, m, l, x
                 project_dir="game_items_detection/models"):
        
        self.config_file = config_file
        self.model_size = model_size
        self.project_dir = project_dir
        
    def train(self, 
              epochs=200,
              batch_size=16,
              image_size=640,
              patience=50,
              device=''):
        """
        训练模型
        
        参数:
            epochs: 训练轮数
            batch_size: 批次大小
            image_size: 图片尺寸
            patience: 早停耐心值（多少轮没改善就停止）
            device: 设备 ('cpu', '0', '0,1' 等)
        """
        
        print("="*60)
        print("开始训练YOLOv8模型")
        print("="*60)
        
        # 检查配置文件
        if not Path(self.config_file).exists():
            print(f"❌ 配置文件不存在: {self.config_file}")
            print("请先运行 yolov8_training_project.py")
            return
        
        # 检查CUDA是否可用
        if device == '':
            device = '0' if torch.cuda.is_available() else 'cpu'
        
        print(f"\n训练配置:")
        print(f"  模型大小: YOLOv8{self.model_size}")
        print(f"  训练轮数: {epochs}")
        print(f"  批次大小: {batch_size}")
        print(f"  图片尺寸: {image_size}")
        print(f"  计算设备: {device}")
        print(f"  早停耐心: {patience}")
        print()
        
        try:
            # 加载预训练模型
            model_name = f'yolov8{self.model_size}.pt'
            print(f"加载预训练模型: {model_name}")
            model = YOLO(model_name)
            
            # 开始训练
            results = model.train(
                data=self.config_file,
                epochs=epochs,
                imgsz=image_size,
                batch=batch_size,
                patience=patience,
                device=device,
                project=self.project_dir,
                name='train',
                exist_ok=True,
                
                # 数据增强参数
                hsv_h=0.015,      # 色调增强
                hsv_s=0.7,        # 饱和度增强
                hsv_v=0.4,        # 明度增强
                degrees=10.0,     # 旋转角度
                translate=0.1,    # 平移
                scale=0.5,        # 缩放
                shear=0.0,        # 剪切
                perspective=0.0,  # 透视
                flipud=0.0,       # 上下翻转
                fliplr=0.5,       # 左右翻转
                mosaic=1.0,       # 马赛克增强
                mixup=0.0,        # 混合增强
                
                # 优化器参数
                optimizer='auto',  # 自动选择优化器
                lr0=0.01,         # 初始学习率
                lrf=0.01,         # 最终学习率
                momentum=0.937,   # 动量
                weight_decay=0.0005,  # 权重衰减
                
                # 其他参数
                save=True,        # 保存检查点
                save_period=10,   # 每N轮保存一次
                workers=8,        # 数据加载线程数
                pretrained=True,  # 使用预训练权重
                verbose=True,     # 详细输出
            )
            
            print(f"\n{'='*60}")
            print("✅ 训练完成！")
            print(f"{'='*60}")
            
            # 显示最佳模型路径
            best_model = Path(self.project_dir) / "train" / "weights" / "best.pt"
            last_model = Path(self.project_dir) / "train" / "weights" / "last.pt"
            
            print(f"\n模型保存位置:")
            print(f"  最佳模型: {best_model}")
            print(f"  最后模型: {last_model}")
            
            # 显示训练结果
            print(f"\n训练结果:")
            results_dir = Path(self.project_dir) / "train"
            print(f"  结果目录: {results_dir}")
            print(f"  查看曲线图: {results_dir}/results.png")
            
            return best_model
            
        except Exception as e:
            print(f"\n❌ 训练失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def validate(self, model_path):
        """验证模型性能"""
        print(f"\n验证模型: {model_path}")
        
        model = YOLO(model_path)
        results = model.val(data=self.config_file)
        
        print("\n验证结果:")
        print(f"  mAP50: {results.box.map50:.4f}")
        print(f"  mAP50-95: {results.box.map:.4f}")
        
        return results

def main():
    # 检查是否安装了ultralytics
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ 缺少ultralytics库！")
        print("请安装: pip install ultralytics")
        return
    
    # 创建训练器
    trainer = ModelTrainer(
        model_size="n",  # nano模型，速度快
        # model_size="s",  # small模型，平衡
        # model_size="m",  # medium模型，准确度高
    )
    
    # 开始训练
    best_model_path = trainer.train(
        epochs=200,       # 训练200轮
        batch_size=16,    # 根据显存调整
        image_size=640,   # 图片尺寸
        patience=50,      # 50轮没改善就停止
    )
    
    # 验证模型
    if best_model_path and Path(best_model_path).exists():
        trainer.validate(best_model_path)
        
        print("\n" + "="*60)
        print("📋 下一步:")
        print("="*60)
        print(f"使用模型进行预测:")
        print(f"  python predict.py --model {best_model_path} --image 你的图片.jpg")
        print("\n或者运行:")
        print(f"  python test_model.py")

if __name__ == "__main__":
    main()
