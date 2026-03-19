import torch
from torch.utils.data import Dataset
import cv2
from pathlib import Path
import numpy as np
from torchvision import transforms
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # 处理损坏的JPEG文件

class CustomDataset(Dataset):
    def __init__(self, data_dir, transform=None, label_transform=None):  # 新增label_transform参数
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.label_transform = label_transform  # 新增标签转换器
        self.image_dir = self.data_dir / 'images'
        self.mask_dir = self.data_dir / 'annotations' / 'trimaps'
        valid_image_files = []
        for f in self.image_dir.glob('*.jpg'):
            base_name = f.stem
            mask_name = base_name + '.png'
            mask_path = self.mask_dir / mask_name
            if f.is_file() and mask_path.is_file():
                try:
                    img = cv2.imread(str(f))
                    if img is not None:
                        msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                        if msk is not None:
                            valid_image_files.append(f)
                except Exception as e:
                    print(f"跳过损坏文件 {f}: {e}")
        self.image_files = valid_image_files
        self.mask_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST)
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        try:
            image_path = self.image_files[idx]
            base_name = image_path.stem
            mask_name = base_name + '.png'
            mask_path = self.mask_dir / mask_name
        except Exception as e:
            print(f"Error loading image {self.image_files[idx].name}")
            return torch.zeros(3,256,256), torch.zeros(256,256).long()
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = mask - 1

        if self.transform:
            image = self.transform(image)
        if self.label_transform:
            mask = self.label_transform(mask)  # 使用独立的标签预处理
            mask = torch.tensor(np.array(self.mask_transform(mask)), dtype=torch.long)

        return image, mask