# 计算特定类别的mIoU值

本脚本用于计算DeepLabV3+模型在验证集上的特定类别IoU值，帮助评估模型在不同类别上的分割性能。

## 功能特点

- 支持对每个类别单独计算IoU值
- 显示评估进度条
- 结果保存到文本文件
- 自动处理模型加载和数据预处理

## 使用方法

在项目根目录下运行以下命令：

```bash
python calculate_class_iou.py --model_path best_deeplabv3.pth
```

### 可选参数

- `--model_path`：模型文件路径（必需）
- `--batch_size`：批量大小，默认为4
- `--num_classes`：类别数量，默认为3
- `--output_file`：结果保存文件名，默认为'iou_results.txt'

### 示例

```bash
# 使用指定的模型文件计算类别IoU
python calculate_class_iou.py --model_path deeplabv3_model.pth

# 使用自定义批量大小和输出文件名
python calculate_class_iou.py --model_path model.pth --batch_size 8 --output_file my_iou_results.txt
```

## 结果说明

脚本会输出每个类别的IoU值和总体mIoU值，并将结果保存到指定的文件中。类别对应关系如下：

- 类别0：背景
- 类别1：宠物轮廓
- 类别2：宠物内部

这些类别名称基于data_loader.py中的mask处理逻辑（mask = mask - 1），适用于宠物分割数据集。

## 依赖项

- torch
- numpy
- torchvision
- opencv-python
- tqdm

确保已安装所有依赖项，可以通过以下命令安装：

```bash
pip install -r requirements.txt
```