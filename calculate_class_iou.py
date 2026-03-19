import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from data_loader import CustomDataset
from model import get_deeplabv3
import argparse
import os
from tqdm import tqdm  # 用于显示进度条

# 计算特定类别的IoU
def calculate_class_iou(pred, target, num_classes=3):
    ious = []
    
    for cls in range(num_classes):
        # 对每个类别单独计算IoU
        pred_cls = (pred == cls).astype(np.float32)
        target_cls = (target == cls).astype(np.float32)
        
        # 计算交集和并集
        intersection = np.sum(pred_cls * target_cls)
        union = np.sum(pred_cls) + np.sum(target_cls) - intersection
        
        # 处理分母为0的情况
        iou = (intersection + 1e-6) / (union + 1e-6) if union > 0 else 0
        ious.append(iou)
        
    return ious

# 计算验证集上的类别IoU
def evaluate_class_iou(model, val_loader, device, num_classes=3):
    model.eval()
    class_ious = np.zeros(num_classes)
    total_samples = 0
    
    with torch.no_grad():
        # 使用tqdm显示进度条
        for images, masks in tqdm(val_loader, desc="评估进度", unit="batch"):
            images = images.to(device)
            masks = masks.to(device)
            
            # 前向传播
            outputs = model(images)
            # 处理不同模型的输出格式
            # 根据model.py中的实现，DeepLabV3Plus直接返回张量，不使用字典格式
            # 但为了兼容性，也保留对字典格式输出的支持
            if isinstance(outputs, dict) and 'out' in outputs:
                outputs = outputs['out']
                
            # 获取预测结果
            pred_masks = torch.argmax(outputs, dim=1).cpu().numpy()
            true_masks = masks.cpu().numpy()
            
            # 对每个图像计算类别IoU
            for pred, true in zip(pred_masks, true_masks):
                ious = calculate_class_iou(pred, true, num_classes)
                class_ious += np.array(ious)
                total_samples += 1
                
    # 计算平均IoU
    avg_class_ious = class_ious / total_samples
    overall_miou = np.mean(avg_class_ious)
    
    return avg_class_ious, overall_miou

# 保存评估结果到文件
def save_results(avg_class_ious, overall_miou, class_names, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("评估结果\n")
        f.write("="*50 + "\n")
        for i, (cls_name, iou) in enumerate(zip(class_names, avg_class_ious)):
            f.write(f"类别 {i} ({cls_name}): IoU = {iou:.4f}\n")
        f.write(f"总体mIoU: {overall_miou:.4f}\n")
    print(f"结果已保存到: {output_file}")

# 加载模型
def load_model(model_path, device, num_classes=3):
    model = get_deeplabv3(num_classes=num_classes).to(device)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # 检查是否是完整的检查点（包含optimizer_state_dict等）
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            # 简单的状态字典，直接加载
            model.load_state_dict(checkpoint, strict=False)
            
        print(f"成功加载模型: {model_path}")
        return model
    except Exception as e:
        print(f"加载模型失败: {e}")
        raise

def main():
    # 参数解析
    parser = argparse.ArgumentParser(description='计算DeepLabV3+模型在验证集上的类别IoU')
    parser.add_argument('--model_path', type=str, required=True, help='模型文件路径')
    parser.add_argument('--batch_size', type=int, default=4, help='批量大小')
    parser.add_argument('--num_classes', type=int, default=3, help='类别数量')
    parser.add_argument('--output_file', type=str, default='iou_results.txt', help='结果保存文件名')
    args = parser.parse_args()
    
    # 设备检测
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    full_dataset = CustomDataset(r'data', transform=transform)
    
    # 分割训练集和验证集（与训练时保持一致）
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # 创建验证数据加载器
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 加载模型
    model = load_model(args.model_path, device, args.num_classes)
    
    # 评估类别IoU
    print("开始评估类别IoU...")
    avg_class_ious, overall_miou = evaluate_class_iou(model, val_loader, device, args.num_classes)
    
    # 打印结果
    # 根据data_loader.py中的mask处理（mask = mask - 1），调整类别名称
    class_names = ['背景', '宠物轮廓', '宠物内部']  # 针对宠物分割数据集的类别名称
    print("\n评估结果:")
    for i, (cls_name, iou) in enumerate(zip(class_names, avg_class_ious)):
        print(f"类别 {i} ({cls_name}): IoU = {iou:.4f}")
    print(f"总体mIoU: {overall_miou:.4f}")
    
    # 保存结果到文件
    save_results(avg_class_ious, overall_miou, class_names, args.output_file)

if __name__ == "__main__":
    main()