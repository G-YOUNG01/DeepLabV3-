import torch
import torch.nn as nn
import torchvision.models as models
from torch.nn import functional as F

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=21, output_stride=16):
        super(DeepLabV3Plus, self).__init__()
        
        # 使用ResNet作为骨干网络
        resnet = models.resnet50(pretrained=True)
        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # ASPP模块
        self.aspp = ASPP(2048, 256, [6, 12, 18])
        
        # 解码器部分
        self.decoder = Decoder(num_classes, 256, 256)
        
    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x_low = x  # 保存低级特征
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.aspp(x)
        x = self.decoder(x, x_low)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)
        return x

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates):
        super(ASPP, self).__init__()
        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ))
        
        for rate in atrous_rates:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ))
        
        modules.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ))
        
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout2d(0.5)
        )
        
    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res[-1] = F.interpolate(res[-1], size=res[0].size()[2:], mode='bilinear', align_corners=True)
        res = torch.cat(res, dim=1)
        return self.project(res)

class Decoder(nn.Module):
    def __init__(self, num_classes, low_level_channels, decoder_channels):
        super(Decoder, self).__init__()
        self.conv1 = nn.Conv2d(low_level_channels, 48, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU()
        self.last_conv = nn.Sequential(
            nn.Conv2d(304, decoder_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(),
            nn.Dropout2d(0.5),
            nn.Conv2d(decoder_channels, num_classes, 1)
        )
        
    def forward(self, x, x_low):
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)
        x_low = self.conv1(x_low)
        x_low = self.bn1(x_low)
        x_low = self.relu(x_low)
        x = torch.cat((x, x_low), dim=1)
        x = self.last_conv(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.conv(x)

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpConv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.up(x)

class PSPModule(nn.Module):
    def __init__(self, in_channels, out_channels, bin_sizes=[1, 2, 3, 6]):
        super(PSPModule, self).__init__()
        self.stages = nn.ModuleList([
            self._make_stage(in_channels, out_channels, size) 
            for size in bin_sizes
        ])
        self.bottleneck = nn.Conv2d(in_channels * 2, out_channels, 1)
        
    def _make_stage(self, in_channels, out_channels, size):
        prior = nn.AdaptiveAvgPool2d(output_size=(size, size))
        conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        return nn.Sequential(prior, conv)
        
    def forward(self, x):
        h, w = x.size(2), x.size(3)
        pyramids = [x]
        for stage in self.stages:
            pyramid = stage(x)
            pyramid = F.interpolate(pyramid, size=(h, w), mode='bilinear', align_corners=True)
            pyramids.append(pyramid)
        output = torch.cat(pyramids, dim=1)
        return self.bottleneck(output)


# 在文件末尾添加模型获取函数
def get_deeplabv3(num_classes=3):
    return DeepLabV3Plus(num_classes=num_classes)
