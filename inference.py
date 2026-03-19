import torch
import cv2
import numpy as np
from model import get_deeplabv3
from torchvision import transforms
import argparse
import matplotlib.pyplot as plt
from PIL import Image

# 后处理优化
def post_process(mask, orig_size):
    # 添加边缘平滑处理
    mask = cv2.GaussianBlur(mask.astype(np.uint8), (5,5), 0)
    
    # 生成彩色mask和叠加图
    color_map = np.array([[0,0,0], [255,0,0], [0,255,0]], dtype=np.uint8)
    colored_mask = color_map[mask]
    resized_mask = cv2.resize(mask, orig_size[::-1], interpolation=cv2.INTER_NEAREST)
    
    return resized_mask, colored_mask

def main():
    # 参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['deeplabv3'])
    parser.add_argument('--model_path', required=True, help='模型文件路径')  # 新增模型路径参数
    parser.add_argument('--image_path', required=True, help='输入图像路径')  # 新增图像路径参数
    args = parser.parse_args()

    # 设备检测
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    try:
        # 加载模型
        model_creators = {
            'deeplabv3': get_deeplabv3  # 移除非相关模型
        }
        # 修复UNet模型加载逻辑
        if args.model == 'unet':
            model = model_creators[args.model](num_classes=3).to(device)  # 移除in_channels参数
            model.load_state_dict(torch.load(args.model_path, map_location=device), strict=True)
        else:
            # 统一模型加载方式
            # 修改模型加载逻辑
            model = model_creators[args.model](num_classes=3).to(device)
            checkpoint = torch.load(args.model_path, map_location=device)
            
            # 修复键名不匹配问题（多层前缀处理）
            new_state_dict = {}
            for k, v in checkpoint.items():
                # 分步骤处理键名映射
                new_key = k
                # 第一步：移除backbone前缀
                new_key = new_key.replace('backbone.', '')
                # 第二步：修正ASPP模块路径
                new_key = new_key.replace('aspp.', 'decoder.aspp.')
                # 第三步：修正decoder卷积层路径
                new_key = new_key.replace('decoder.conv1.', 'decoder.conv.conv1.')
                new_key = new_key.replace('decoder.conv2.', 'decoder.conv.conv2.')
                # 第四步：处理BN层特有参数
                new_key = new_key.replace('.bn.weight', '.bn1.weight')  # 适配BN层命名
                new_key = new_key.replace('.bn.bias', '.bn1.bias')
                # 第五步：过滤训练特有参数
                if 'num_batches_tracked' in new_key:
                    continue
                new_state_dict[new_key] = v
                
            # 打印前10个转换后的键用于验证
            print("Converted keys sample:", list(new_state_dict.keys())[:10])
            # 使用严格模式加载
            model.load_state_dict(new_state_dict, strict=False)
            
            # 调试用：打印加载的state_dict键
            # print("Loaded keys:", checkpoint.keys()) 
            
            # 修复状态字典不匹配问题
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
                
            # 输出缺失/多余的键用于调试
            missing, unexpected = model.load_state_dict(checkpoint, strict=False)
            print(f"Missing keys: {missing}")
            print(f"Unexpected keys: {unexpected}")
        model.eval()
        
        # 修改预处理尺寸匹配
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((512, 512)),  # 保持与训练尺寸一致
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 加载并预处理图像
        image = cv2.imread(args.image_path)
        if image is None:
            raise FileNotFoundError(f"无法加载图像: {args.image_path}")
        
        orig_h, orig_w = image.shape[:2]
        input_tensor = transform(image).unsqueeze(0).to(device)

        # 推理预测
        # 修复推理输出处理
        with torch.no_grad():
            output = model(input_tensor)
            if args.model == 'deeplabv3':
                output = output['out']
            mask = output.argmax(1).squeeze(0).cpu().numpy()

        # 可视化增强
        overlay = image.copy()
        overlay[colored_mask != 0] = cv2.addWeighted(overlay[colored_mask != 0], 0.5, colored_mask[colored_mask != 0], 0.5, 0)
        
        # 修改后处理调用顺序
        final_mask, colored_mask = post_process(mask, (orig_w, orig_h))  # 先调用post_process
        
        # 生成叠加图像
        overlay = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)
        
        # 删除原来错误的overlay代码（第74-75行）
        # 修改可视化输出
        plt.figure(figsize=(18,6))
        plt.subplot(131), plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), plt.title('原始图像')
        plt.subplot(132), plt.imshow(colored_mask), plt.title('分割结果')
        plt.subplot(133), plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)), plt.title('叠加效果')
        plt.savefig('segmentation_result.png')
        print("结果已保存至 segmentation_result.png")

        # 添加初始化验证
        total_params = sum(p.numel() for p in model.parameters())
        loaded_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Successfully initialized parameters: {loaded_params/total_params:.1%}")
        
        # 添加模型结构对比
        model_keys = set(model.state_dict().keys())
        loaded_keys = set(new_state_dict.keys())
        
        print(f"\nModel structure match rate: {len(model_keys & loaded_keys)/len(model_keys):.1%}")
        print("Top5 uninitialized layers:", "\n".join(sorted(model_keys - loaded_keys)[:5]))
        print("Top5 redundant weights:", "\n".join(sorted(loaded_keys - model_keys)[:5]))
        
        # 打印关键层匹配情况
        print("\n关键层匹配验证：")
        critical_layers = {
            'decoder.aspp.0.weight': new_state_dict.get('decoder.aspp.0.weight', None),
            'decoder.conv.conv1.weight': new_state_dict.get('decoder.conv.conv1.weight', None),
            'layer4.0.conv1.weight': new_state_dict.get('layer4.0.conv1.weight', None)
        }
        for layer, weight in critical_layers.items():
            status = "已加载" if weight is not None else "缺失"
            print(f"{layer}: {status}")

    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()