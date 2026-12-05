"""Intracranial hemorrhage detection on head CT (RSNA 2019 dataset).

Classifies single slices into "any" plus five hemorrhage subtypes.
Run: python -m medml.ich --data data/ich --out runs/ich
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from medml import engine

CLASSES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
CLASS_WEIGHTS = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # the challenge counts "any" twice
WINDOWS = [(40, 80), (80, 200), (600, 2800)]  # (center, width): brain, subdural, bone


def read_labels(csv_path):
    """Turn the long `ID_<image>_<subtype>,Label` table into one row per image."""
    table = pd.read_csv(csv_path).drop_duplicates("ID")
    parts = table["ID"].str.rsplit("_", n=1, expand=True)
    table["image"], table["subtype"] = parts[0], parts[1]
    wide = table.pivot(index="image", columns="subtype", values="Label")
    return wide[CLASSES].dropna().astype(int).reset_index()


def add_patient_ids(labels, image_dir, cache):
    """Read PatientID from every DICOM header once, so splits can keep patients apart."""
    if cache.exists():
        known = pd.read_csv(cache)
        if set(labels["image"]) <= set(known["image"]):
            return labels.merge(known, on="image")
    patients = [
        pydicom.dcmread(image_dir / f"{image}.dcm", stop_before_pixels=True).PatientID
        for image in labels["image"]
    ]
    known = pd.DataFrame({"image": labels["image"], "patient": patients})
    cache.parent.mkdir(parents=True, exist_ok=True)
    known.to_csv(cache, index=False)
    return labels.merge(known, on="image")


def split_by_patient(table, seed):
    """80/10/10 split in which no patient appears in two parts."""
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, rest_idx = next(outer.split(table, groups=table["patient"]))
    rest = table.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(inner.split(rest, groups=rest["patient"]))
    return table.iloc[train_idx], rest.iloc[val_idx], rest.iloc[test_idx]


def to_hounsfield(ds):
    pixels = ds.pixel_array.astype(np.float32)
    slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
    # Some files in this dataset store 12-bit values as unsigned with a wrong intercept.
    if ds.BitsStored == 12 and ds.PixelRepresentation == 0 and intercept > -100:
        pixels = pixels + 1000
        pixels[pixels >= 4096] -= 4096
        intercept = -1000.0
    return pixels * slope + intercept


def apply_windows(hu):
    """Stack three intensity windows into a 3-channel image scaled to [0, 1]."""
    channels = [np.clip((hu - (c - w / 2)) / w, 0, 1) for c, w in WINDOWS]
    return np.stack(channels).astype(np.float32)


class SliceDataset(Dataset):
    def __init__(self, table, image_dir, size=256):
        self.images = table["image"].tolist()
        self.labels = torch.tensor(table[CLASSES].to_numpy(), dtype=torch.float32)
        self.image_dir, self.size = Path(image_dir), size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        ds = pydicom.dcmread(self.image_dir / f"{self.images[index]}.dcm")
        image = torch.from_numpy(apply_windows(to_hounsfield(ds)))
        image = nn.functional.interpolate(
            image[None], size=(self.size, self.size), mode="bilinear", align_corners=False
        )[0]
        return (image,), self.labels[index]


class WeightedBCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weights", torch.tensor(CLASS_WEIGHTS))

    def forward(self, logits, target):
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (loss * self.weights).sum(1).mean() / self.weights.sum()


def metrics(logits, target):
    """Weighted log loss (as in the challenge) and ROC AUC for each class."""
    result = {"weighted_log_loss": WeightedBCE()(logits, target).item()}
    probabilities = logits.sigmoid().numpy()
    truth = target.numpy()
    for i, name in enumerate(CLASSES):
        both_present = 0 < truth[:, i].sum() < len(truth)
        result[f"auc_{name}"] = float(roc_auc_score(truth[:, i], probabilities[:, i])) if both_present else None
    return result


def build_model(pretrained=True):
    model = models.resnet50(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def main(argv=None):
    parser = engine.base_parser(__doc__, batch_size=32, lr=1e-4, epochs=5)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args(argv)
    engine.seed_everything(args.seed)

    image_dir = args.data / "stage_2_train"
    labels = read_labels(args.data / "stage_2_train.csv")
    table = add_patient_ids(labels, image_dir, args.out / "patients.csv")
    parts = split_by_patient(table, args.seed)
    if args.limit:
        parts = [p.sample(min(args.limit, len(p)), random_state=args.seed) for p in parts]

    loaders = [
        engine.make_loader(SliceDataset(part, image_dir, args.size), args, train=i == 0)
        for i, part in enumerate(parts)
    ]
    model = build_model(not args.no_pretrained)
    return engine.fit(model, loaders, WeightedBCE(), metrics, "weighted_log_loss", args)


if __name__ == "__main__":
    main()
