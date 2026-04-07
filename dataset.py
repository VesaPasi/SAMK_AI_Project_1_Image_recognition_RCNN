## Loads images and prepares training data entries

import torch
import augmentations as aug
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor


class ObjDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        
        if transform is None:
            self.transform = aug.No_transform()
        else:
            self.transform = aug.Compose(transform)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # TODO 1: Get the row number idx from dataframe
        # your code here
        row = self.df.iloc[idx]

        img = Image.open(row["images"]).convert("RGB")
        img = ImageOps.exif_transpose(img)  # Handle EXIF orientation if needed
        w, h = img.size
        image = to_tensor(img)

        boxes, labels = [], []
        with open(row["labels"]) as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.split())
                x1 = (xc - bw/2) * w
                y1 = (yc - bh/2) * h
                x2 = (xc + bw/2) * w
                y2 = (yc + bh/2) * h
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls) + 1)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        # TODO 2: Return what you need from this class
        # your code here yes

        # Apply augmentations
        image, target = self.transform(image, target)

        return image, target
