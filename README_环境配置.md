# DeepLabV3+ 项目环境配置指南

## 项目简介
这是一个基于PyTorch实现的DeepLabV3+语义分割项目，用于宠物图像分割任务。

## 环境要求
- Python 3.7+
- CUDA 10.0+ (可选，用于GPU加速)

## 快速安装

### Windows用户
双击运行 `install_dependencies.bat` 文件，或在命令行中执行：
```bash
install_dependencies.bat
```

### Linux/Mac用户
在终端中执行：
```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
```

### 手动安装
如果自动安装脚本不工作，可以手动安装：
```bash
pip install -r requirements.txt
```

## 依赖库说明

### 核心依赖
- **torch**: PyTorch深度学习框架
- **torchvision**: 计算机视觉工具包
- **opencv-python**: 图像处理库
- **Pillow**: Python图像处理库
- **numpy**: 科学计算库
- **matplotlib**: 数据可视化库
- **tensorboard**: 训练监控工具

### 版本要求
- torch >= 1.9.0
- torchvision >= 0.10.0
- opencv-python >= 4.5.0
- Pillow >= 8.0.0
- numpy >= 1.19.0
- matplotlib >= 3.3.0
- tensorboard >= 2.4.0

## GPU支持（可选）
如果你有NVIDIA GPU，建议安装CUDA版本的PyTorch以获得更好的性能：

1. 访问 https://pytorch.org/get-started/locally/
2. 选择你的系统配置
3. 使用提供的命令安装CUDA版本的PyTorch

例如：
```bash
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
```

## 验证安装
安装完成后，可以运行以下命令验证环境：
```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import cv2; print(f'OpenCV版本: {cv2.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
```

## 常见问题

### 1. 安装失败
- 确保Python版本 >= 3.7
- 尝试升级pip: `pip install --upgrade pip`
- 如果网络问题，可以使用国内镜像源

### 2. CUDA相关错误
- 确保NVIDIA驱动已正确安装
- 检查CUDA版本与PyTorch版本兼容性
- 可以先用CPU版本测试功能

### 3. 内存不足
- 减少batch_size
- 使用更小的图像尺寸
- 考虑使用梯度累积

## 项目文件说明
- `train.py`: 训练脚本
- `inference.py`: 推理脚本
- `model.py`: 模型定义
- `data_loader.py`: 数据加载器
- `requirements.txt`: 依赖库列表
- `install_dependencies.bat`: Windows安装脚本
- `install_dependencies.sh`: Linux/Mac安装脚本

## 使用示例
```bash
# 训练模型
python train.py --model deeplabv3 --batch_size 4 --lr 0.001 --epochs 50

# 推理测试
python inference.py --model deeplabv3 --model_path deeplabv3_model.pth --image_path test_image.jpg
``` 