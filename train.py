import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from data_loader import CustomDataset
from model import get_deeplabv3  # 移除非相关导入
import argparse
from torch.utils.tensorboard import SummaryWriter
import os
import datetime

# 训练配置
def train_model(args):
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((512, 512)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    full_dataset = CustomDataset(r'data', transform=transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # 模型初始化
    model_creators = {
        'deeplabv3': get_deeplabv3  # 仅保留DeepLabV3+
    }
    model = model_creators[args.model](num_classes=3).to(device)
    
    # 优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2)
    criterion = torch.nn.CrossEntropyLoss()

    # 训练循环
    # 训练循环
    best_miou = 0
    for epoch in range(args.epochs):
        model.train()
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            # 前向传播
            outputs = model(images)
            if args.model == 'deeplabv3':
                outputs = outputs['out']
            
            # 计算损失
            loss = criterion(outputs, masks)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        # 验证阶段
        val_loss, miou = validate(model, val_loader, criterion)
        writer.add_scalar('Val/mIoU', miou, epoch)
        
        # 保存最佳模型
        if miou > best_miou:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f'best_{args.model}.pth')
            best_miou = miou

    # 补充验证函数实现
    def validate(model, val_loader, criterion):
        model.eval()
        total_loss = 0.0
        total_iou = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                if args.model == 'deeplabv3':
                    outputs = outputs['out']
                    
                loss = criterion(outputs, masks)
                total_loss += loss.item()
                
                # 计算mIoU
                pred_masks = outputs.argmax(1)
                iou = calculate_iou(pred_masks, masks)
                total_iou += iou
                
        return total_loss / len(val_loader), total_iou / len(val_loader)
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['deeplabv3', 'pspnet', 'unet'])
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_model(args)


def calculate_iou(pred, target):
    # 确保输入是二值化的
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)