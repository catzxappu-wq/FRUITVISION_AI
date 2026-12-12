"""
FRUITVISION AI - Shared PyTorch CNN & Transfer-Learning Training Utilities
Used by Phase 6 (Ripeness) and Phase 7 (Freshness & Defect) trainers.
"""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402

_ORIG_GAI = socket.getaddrinfo


def _ipv4_gai(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GAI(host, port, socket.AF_INET, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GAI(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_gai

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


class BaselineProduceCNN(nn.Module):
    """Lightweight 3-stage CNN baseline for produce condition classification."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_mobilenet_v2(num_classes: int, freeze_backbone_layers: int = 12) -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for idx, child in enumerate(model.features):
        if idx < freeze_backbone_layers:
            for param in child.parameters():
                param.requires_grad = False
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, num_classes),
    )
    return model


def build_image_loaders(
    data_dir: Path, img_size: int, batch_size: int
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], torch.Tensor]:
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    counts = np.bincount(train_ds.targets, minlength=len(train_ds.classes)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(train_ds.classes) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, train_ds.classes, class_weights


def run_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer=None, device: str = "cpu"
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += imgs.size(0)

    return total_loss / max(1, total), correct / max(1, total)


def evaluate_predictions(model: nn.Module, loader: DataLoader, device: str) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            logits = model(imgs.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(targets.numpy().tolist())
    return np.array(y_true), np.array(y_pred)


def save_training_and_cm_plots(
    history: Dict[str, List[float]], cm: np.ndarray, class_names: List[str], out_dir: Path, prefix: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_acc"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_acc"], marker="o", label="Train Acc")
    axes[0].plot(epochs, history["val_acc"], marker="s", label="Val Acc")
    axes[0].set_title(f"{prefix} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[1].set_title(f"{prefix} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix.lower()}_training_curves.png", dpi=150)
    plt.close(fig)

    fig_cm, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{prefix} Test Confusion Matrix")
    fig_cm.tight_layout()
    fig_cm.savefig(out_dir / f"{prefix.lower()}_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)


def train_and_evaluate_variant(
    arch_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: List[str],
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    img_size: int,
    device: str,
    save_path: Path,
    results_dir: Path,
) -> Dict:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer=optimizer, device=device)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer=None, device=device)
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))

        print(
            f"  [{arch_name}] Epoch {ep}/{epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arch": arch_name,
                    "classes": class_names,
                    "img_size": img_size,
                    "state_dict": model.state_dict(),
                },
                save_path,
            )

    ckpt = torch.load(save_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    y_true, y_pred = evaluate_predictions(model, test_loader, device)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    macro_f1 = float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2])
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    save_training_and_cm_plots(history, cm, class_names, results_dir, arch_name)

    return {
        "architecture": arch_name,
        "epochs": epochs,
        "img_size": img_size,
        "train_seconds": round(time.time() - t0, 1),
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(acc, 4),
        "test_precision_weighted": round(float(prec), 4),
        "test_recall_weighted": round(float(rec), 4),
        "test_f1_weighted": round(float(f1), 4),
        "test_f1_macro": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "history": history,
        "checkpoint_path": Config.to_project_rel(save_path),
    }
