"""Training loop and command-line options shared by the three projects."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def base_parser(description, batch_size, lr, epochs):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="dataset root folder")
    parser.add_argument("--out", type=Path, required=True, help="folder for checkpoint and metrics")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="use only this many samples per split (smoke test)")
    parser.add_argument("--no-pretrained", action="store_true", help="skip downloading pretrained weights")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, args, train):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=train, num_workers=args.workers)


@torch.no_grad()
def predict(model, loader, device):
    """Return (outputs, targets) for a loader that yields (inputs_tuple, target)."""
    model.eval()
    outputs, targets = [], []
    for inputs, target in loader:
        outputs.append(model(*(x.to(device) for x in inputs)).cpu())
        targets.append(target)
    return torch.cat(outputs), torch.cat(targets)


def fit(model, loaders, loss_fn, metric_fn, monitor, args, extra=None):
    """Train, keep the epoch with the lowest validation `monitor`, then score the test split once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loss_fn.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader, val_loader, test_loader = loaders
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "best.pt"
    best, history = float("inf"), []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for inputs, target in train_loader:
            optimizer.zero_grad()
            output = model(*(x.to(device) for x in inputs))
            loss = loss_fn(output, target.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
            count += len(target)
        scheduler.step()

        metrics = metric_fn(*predict(model, val_loader, device))
        history.append({"epoch": epoch, "train_loss": total / count, **metrics})
        print(json.dumps(history[-1]))
        if metrics[monitor] < best:
            best = metrics[monitor]
            torch.save({"model": model.state_dict(), **(extra or {})}, checkpoint)

    if not checkpoint.exists():
        raise RuntimeError(f"validation {monitor} was never finite; no checkpoint written")
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    test = metric_fn(*predict(model, test_loader, device))
    (args.out / "metrics.json").write_text(json.dumps({"history": history, "test": test}, indent=2))
    print("test", json.dumps(test))
    return test
