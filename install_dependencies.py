"""
一键安装所有依赖
"""

import subprocess
import sys

def install_package(package):
    """安装单个包"""
    print(f"正在安装 {package}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} 安装成功")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ {package} 安装失败")
        return False

def main():
    print("="*60)
    print("YOLOv8训练依赖安装")
    print("="*60)
    
    # 必需的包
    packages = [
        "ultralytics",      # YOLOv8
        "albumentations",   # 数据增强
        "opencv-python",    # 图像处理
        "pyyaml",          # 配置文件
        "pillow",          # 图像处理
        "numpy",           # 数值计算
    ]
    
    # 可选的包
    optional_packages = [
        "labelImg",        # 数据标注工具（可选）
    ]
    
    print("\n将安装以下必需依赖:")
    for pkg in packages:
        print(f"  - {pkg}")
    
    print("\n开始安装...\n")
    
    success_count = 0
    fail_count = 0
    
    for package in packages:
        if install_package(package):
            success_count += 1
        else:
            fail_count += 1
        print()
    
    # 询问是否安装可选包
    print("\n" + "="*60)
    print("可选依赖")
    print("="*60)
    print("\nLabelImg是一个图形化标注工具")
    choice = input("是否安装LabelImg？(y/n): ").lower()
    
    if choice == 'y':
        print()
        if install_package("labelImg"):
            success_count += 1
        else:
            fail_count += 1
    
    # 显示结果
    print("\n" + "="*60)
    print("安装结果")
    print("="*60)
    print(f"成功: {success_count} 个")
    print(f"失败: {fail_count} 个")
    
    if fail_count == 0:
        print("\n✅ 所有依赖安装成功！")
        print("\n下一步:")
        print("  python run.py  # 启动交互式菜单")
    else:
        print("\n⚠️  部分依赖安装失败")
        print("请手动安装失败的包，或检查网络连接")
    
    # 验证安装
    print("\n" + "="*60)
    print("验证安装")
    print("="*60)
    
    checks = {
        "ultralytics": "ultralytics",
        "albumentations": "albumentations",
        "opencv-python": "cv2",
        "pyyaml": "yaml",
    }
    
    for pkg_name, import_name in checks.items():
        try:
            __import__(import_name)
            print(f"✅ {pkg_name}")
        except ImportError:
            print(f"❌ {pkg_name} - 未正确安装")
    
    # 检查CUDA
    print("\n" + "="*60)
    print("GPU检查")
    print("="*60)
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ 检测到GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA版本: {torch.version.cuda}")
            print("   训练将使用GPU加速")
        else:
            print("⚠️  未检测到GPU")
            print("   训练将使用CPU（速度较慢）")
            print("   建议使用GPU进行训练")
    except ImportError:
        print("⚠️  无法检查GPU状态")

if __name__ == "__main__":
    main()
