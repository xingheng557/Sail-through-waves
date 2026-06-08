# fusion_dataset.py
import os
import numpy as np
import cv2
from ultralytics.data.dataset import YOLODataset

class FusionDataset(YOLODataset):
    def __init__(self, radar_map_dir, split='train', *args, **kwargs):
        """
        radar_map_dir : str  雷达特征图根目录（如 r'E:\waterscenes'），其下应有 train/ val/ test/ 子目录
        split         : str  当前数据集划分 ('train', 'val', 'test')
        """
        super().__init__(*args, **kwargs)
        self.radar_map_dir = radar_map_dir
        self.split = split   # 直接使用传入的 split，避免依赖基类的属性
        print(f"FusionDataset: radar maps from {self.radar_map_dir}, split={self.split}")

    def load_image(self, index):
        # 基类方法返回 (img, (h0, w0), (h, w))，img 形状 (3, H, W)，已归一化
        img, (h0, w0), (h, w) = super().load_image(index)

        # 构造对应 .npy 文件路径
        img_name = os.path.splitext(os.path.basename(self.im_files[index]))[0]
        radar_path = os.path.join(self.radar_map_dir, self.split, f"{img_name}.npy")

        if os.path.exists(radar_path):
            radar_map = np.load(radar_path)  # (C, H, W)
            # 若尺寸不匹配则 resize
            if radar_map.shape[1] != h or radar_map.shape[2] != w:
                radar_map = np.stack([cv2.resize(ch, (w, h)) for ch in radar_map])
        else:
            # 无雷达数据时，填充零（4通道，可根据实际调整）
            radar_map = np.zeros((4, h, w), dtype=np.float32)

        # 通道拼接：(3, H, W) + (C, H, W) -> (3+C, H, W)
        fused_img = np.concatenate([img, radar_map], axis=0)
        return fused_img, (h0, w0), (h, w)