"""Ejection fraction from echocardiogram video (EchoNet-Dynamic dataset).

Run: python -m medml.echo --data data/echo --out runs/echo
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import video

from medml import engine

# Channel statistics of the Kinetics-400 weights, on a [0, 1] scale
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def read_video(path):
    """Return all frames as a (frames, height, width, 3) RGB uint8 array."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise IOError(f"could not read any frame from {path}")
    return np.stack(frames)


def sample_clip(frames, length, period, random_start):
    """Take `length` frames, every `period`-th one; pad short videos with the last frame."""
    span = (length - 1) * period + 1
    spare = max(len(frames) - span, 0)
    start = int(torch.randint(spare + 1, ())) if random_start else spare // 2
    indices = np.minimum(start + period * np.arange(length), len(frames) - 1)
    return frames[indices]


class EchoDataset(Dataset):
    def __init__(self, table, video_dir, train, length=32, period=2):
        self.names = [n if n.lower().endswith(".avi") else f"{n}.avi" for n in table["FileName"]]
        self.targets = torch.tensor(table["EF"].to_numpy(), dtype=torch.float32).view(-1, 1)
        self.video_dir, self.train = Path(video_dir), train
        self.length, self.period = length, period

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        frames = read_video(self.video_dir / self.names[index])
        clip = sample_clip(frames, self.length, self.period, random_start=self.train)
        clip = torch.from_numpy(clip.copy()).permute(3, 0, 1, 2).float() / 255
        return ((clip - MEAN) / STD,), self.targets[index]


class EFModel(nn.Module):
    """R(2+1)D-18 that outputs ejection fraction in percent."""

    def __init__(self, mean=55.0, std=12.0, pretrained=True):
        super().__init__()
        self.net = video.r2plus1d_18(weights="DEFAULT" if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, clip):
        return self.net(clip) * self.std + self.mean


def metrics(prediction, target):
    error = prediction - target
    spread = ((target - target.mean()) ** 2).sum().item()
    return {
        "mae": error.abs().mean().item(),
        "rmse": error.pow(2).mean().sqrt().item(),
        "r2": 1 - error.pow(2).sum().item() / spread if spread else None,
    }


def main(argv=None):
    parser = engine.base_parser(__doc__, batch_size=8, lr=1e-4, epochs=25)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--period", type=int, default=2)
    args = parser.parse_args(argv)
    engine.seed_everything(args.seed)

    table = pd.read_csv(args.data / "FileList.csv")
    split = table["Split"].str.upper()
    parts = [table[split == name] for name in ("TRAIN", "VAL", "TEST")]  # official split
    if args.limit:
        parts = [p.head(args.limit) for p in parts]

    loaders = [
        engine.make_loader(
            EchoDataset(part, args.data / "Videos", i == 0, args.frames, args.period), args, train=i == 0
        )
        for i, part in enumerate(parts)
    ]
    train_ef = parts[0]["EF"]
    model = EFModel(train_ef.mean(), train_ef.std(), pretrained=not args.no_pretrained)
    return engine.fit(model, loaders, nn.SmoothL1Loss(), metrics, "mae", args)


if __name__ == "__main__":
    main()
