"""Bone age in months from pediatric hand X-rays (RSNA 2017 dataset).

Run: python -m medml.boneage --data data/boneage --out runs/boneage
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset
from torchvision import models
from torchvision.transforms import v2

from medml import engine

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def read_labels(csv_path):
    """Return columns id, months, male."""
    table = pd.read_csv(csv_path)
    table.columns = [c.strip().lower() for c in table.columns]
    table = table.rename(columns={"boneage": "months"})
    table["male"] = table["male"].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if table["male"].isna().any():
        raise ValueError(f"unrecognised values in the 'male' column of {csv_path}")
    return table[["id", "months", "male"]]


def split_table(table, seed):
    """Random 80/10/10 split."""
    order = np.random.RandomState(seed).permutation(len(table))
    a, b = int(0.8 * len(table)), int(0.9 * len(table))
    return table.iloc[order[:a]], table.iloc[order[a:b]], table.iloc[order[b:]]


def pad_to_square(image):
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color=0)


class BoneAgeDataset(Dataset):
    def __init__(self, table, image_dir, train, size=384):
        self.ids = table["id"].tolist()
        self.male = torch.tensor(table["male"].to_numpy(), dtype=torch.float32).view(-1, 1)
        self.months = torch.tensor(table["months"].to_numpy(), dtype=torch.float32).view(-1, 1)
        self.image_dir = Path(image_dir)
        augment = [v2.RandomHorizontalFlip(), v2.RandomAffine(15, translate=(0.05, 0.05), scale=(0.9, 1.1))]
        self.transform = v2.Compose(
            [v2.ToImage(), v2.Resize((size, size), antialias=True)]
            + (augment if train else [])
            + [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image = Image.open(self.image_dir / f"{self.ids[index]}.png").convert("L")
        image = pad_to_square(image).convert("RGB")
        return (self.transform(image), self.male[index]), self.months[index]


class BoneAgeModel(nn.Module):
    """ResNet-50 image features joined with the child's sex."""

    def __init__(self, mean=127.0, std=41.0, pretrained=True):
        super().__init__()
        self.backbone = models.resnet50(weights="DEFAULT" if pretrained else None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(features + 32, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 1))
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, image, male):
        joined = torch.cat([self.backbone(image), self.sex(male)], dim=1)
        return self.head(joined) * self.std + self.mean


def metrics(prediction, target):
    return {"mae_months": (prediction - target).abs().mean().item()}


def main(argv=None):
    parser = engine.base_parser(__doc__, batch_size=16, lr=1e-4, epochs=30)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args(argv)
    engine.seed_everything(args.seed)

    parts = split_table(read_labels(args.data / "train.csv"), args.seed)
    if args.limit:
        parts = [p.head(args.limit) for p in parts]

    loaders = [
        engine.make_loader(BoneAgeDataset(part, args.data / "train", i == 0, args.size), args, train=i == 0)
        for i, part in enumerate(parts)
    ]
    months = parts[0]["months"]
    model = BoneAgeModel(months.mean(), months.std(), pretrained=not args.no_pretrained)
    return engine.fit(model, loaders, nn.L1Loss(), metrics, "mae_months", args)


if __name__ == "__main__":
    main()
