"""19-class Cityscapes / BDD100K semantic segmentation taxonomy, frequency tiers, and RGB palette."""

import numpy as np

IGNORE = 255

CLASSES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)

CLASSES_VI = {
    "road": "Mặt đường",
    "sidewalk": "Vỉa hè",
    "building": "Công trình",
    "wall": "Tường",
    "fence": "Hàng rào",
    "pole": "Cột",
    "traffic light": "Đèn giao thông",
    "traffic sign": "Biển báo",
    "vegetation": "Cây cối",
    "terrain": "Địa hình",
    "sky": "Bầu trời",
    "person": "Người đi bộ",
    "rider": "Người lái xe 2 bánh",
    "car": "Ô tô",
    "truck": "Xe tải",
    "bus": "Xe buýt",
    "train": "Tàu hỏa",
    "motorcycle": "Xe máy",
    "bicycle": "Xe đạp",
}

COLORS = (
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
)

# Frequency tiers used in EDA & stratified evaluation reports
CLASS_GROUPS = {
    "head": ("road", "sky", "vegetation", "building", "car"),
    "medium": ("sidewalk", "terrain", "truck", "pole", "fence", "bus", "wall", "person"),
    "tail": ("traffic sign", "traffic light", "bicycle", "motorcycle", "train", "rider"),
}

CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}
COLOR_TO_ID = {rgb: idx for idx, rgb in enumerate(COLORS)}

PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[: len(CLASSES)] = COLORS
