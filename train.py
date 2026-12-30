"""
train.py
Moduł treningu oraz ewaluacji zamrożonej sieci CustomHistologyCNN dla Etapu 1:
- Domyślne uruchomienie (python train.py): pełny trening od zera z Early Stoppingiem.
- Flaga --eval-only (python train.py --eval-only): sprawdzenie zamrożonego modelu na zbiorze
  testowym bez ponownego uczenia i bez nadpisywania zapisanych wag.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CustomHistologyCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


def set_seed(seed: int) -> None:
    """Ustala ziarna generatorów losowych dla powtarzalności obliczeń."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transform(image_size: int) -> transforms.Compose:
    """Skaluje obrazy wejściowe do przedziału [-1, 1] (wspólne dla train.py oraz cav.py)."""
    return transforms.Compose([
        transforms.Resize((int(image_size), int(image_size))),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def load_dataloaders(
    datasets_dir: str,
    image_size: int,
    batch_size: int,
    seed: int,
    expected_classes: List[str],
    eval_only: bool = False,
) -> Tuple[Dict[str, DataLoader], List[str]]:
    cls_root = os.path.join(datasets_dir, "classification")
    tf = get_transform(image_size)
    split_names = ("test",) if eval_only else ("train", "val", "test")

    splits: Dict[str, datasets.ImageFolder] = {}
    for s_name in split_names:
        s_dir = os.path.join(cls_root, s_name)
        if not os.path.isdir(s_dir):
            raise FileNotFoundError(f"Brak katalogu '{s_dir}'. Uruchom najpierw generator.py.")
        ds = datasets.ImageFolder(root=s_dir, transform=tf)
        if list(ds.classes) != list(expected_classes):
            raise ValueError(f"Niezgodność kolejności klas: {ds.classes} != {expected_classes}")
        splits[s_name] = ds

    loaders: Dict[str, DataLoader] = {}
    if not eval_only:
        g_loader = torch.Generator().manual_seed(seed)
        loaders["train"] = DataLoader(
            splits["train"], batch_size=batch_size, shuffle=True, num_workers=0, generator=g_loader
        )
        loaders["val"] = DataLoader(splits["val"], batch_size=batch_size, shuffle=False, num_workers=0)
    loaders["test"] = DataLoader(splits["test"], batch_size=batch_size, shuffle=False, num_workers=0)

    return loaders, list(expected_classes)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            n = labels.size(0)
            total_loss += float(loss.item()) * n
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(n)

    return total_loss / max(1, total), 100.0 * correct / max(1, total)


@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
    pos_idx: int = 1,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_true: List[int] = []
    all_pred: List[int] = []

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += float(criterion(logits, labels).item()) * labels.size(0)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(logits.argmax(dim=1).cpu().tolist())

    y_true, y_pred = np.array(all_true), np.array(all_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    return {
        "num_test_samples": int(len(all_true)),
        "class_names": class_names,
        "test_loss": round(total_loss / max(1, len(all_true)), 6),
        "test_acc_pct": round(100.0 * float((y_true == y_pred).mean()), 2),
        "positive_class": class_names[pos_idx],
        "precision": round(float(prec[pos_idx]), 4),
        "recall": round(float(rec[pos_idx]), 4),
        "f1_score": round(float(f1[pos_idx]), 4),
        "confusion_matrix": cm.tolist(),
    }


def plot_learning_curves(history: List[Dict[str, float]], best_epoch: int, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ep = [int(r["epoch"]) for r in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ax1.plot(ep, [r["train_loss"] for r in history], "o-", markersize=3.5, label="Train Loss", color="#2563eb")
    ax1.plot(ep, [r["val_loss"] for r in history], "s-", markersize=3.5, label="Val Loss", color="#dc2626")
    ax1.axvline(best_epoch, color="#059669", linestyle="--", label=f"Najlepsza epoka ({best_epoch})")
    ax1.set_title("Funkcja straty (Cross-Entropy)")
    ax1.set_xlabel("Epoka")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.plot(ep, [r["train_acc_pct"] for r in history], "o-", markersize=3.5, label="Train Acc (%)", color="#2563eb")
    ax2.plot(ep, [r["val_acc_pct"] for r in history], "s-", markersize=3.5, label="Val Acc (%)", color="#dc2626")
    ax2.axvline(best_epoch, color="#059669", linestyle="--", label=f"Najlepsza epoka ({best_epoch})")
    ax2.set_title("Dokładność klasyfikacji (%)")
    ax2.set_xlabel("Epoka")
    ax2.set_ylim(0.0, 103.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def print_metrics(metrics: Dict[str, Any], title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"  Próbki testowe: {metrics['num_test_samples']} | Dokładność: {metrics['test_acc_pct']:.2f}% (strata: {metrics['test_loss']:.4f})")
    print(
        f"  Klasa {metrics['positive_class']}: "
        f"Precision = {metrics['precision']:.4f} | Recall = {metrics['recall']:.4f} | F1 = {metrics['f1_score']:.4f}"
    )
    print("  Macierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    for cls_name, row in zip(metrics["class_names"], metrics["confusion_matrix"]):
        print(f"    {cls_name:18s}: {row}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening lub weryfikacja sieci CustomHistologyCNN (Etap 1).")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--eval-only", action="store_true", help="Oceń zamrożony model bez ponownego treningu.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    set_seed(seed)

    datasets_dir = os.path.join(BASE_DIR, cfg["paths"]["datasets_dir"])
    models_dir = os.path.join(BASE_DIR, cfg["paths"]["models_dir"])
    logs_dir = os.path.join(BASE_DIR, cfg["paths"]["logs_dir"])
    ckpt_path = os.path.join(models_dir, cfg["paths"]["best_model_name"])

    image_size = int(cfg["generator"]["image_size"])
    expected_classes = [c["name"] for c in cfg["generator"]["classes"]]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    pos_idx = int(cfg["cav"]["target_class_index"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, class_names = load_dataloaders(
        datasets_dir, image_size, int(t_cfg["batch_size"]), seed, expected_classes, eval_only=args.eval_only
    )
    model = CustomHistologyCNN(
        image_size=image_size,
        conv_channels=m_cfg["conv_channels"],
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_classes=len(class_names),
        dropout_p=float(m_cfg["dropout_p"]),
    ).to(device)
    criterion = nn.CrossEntropyLoss()

    if args.eval_only:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Brak zapisanego modelu: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        metrics = evaluate_test_set(model, loaders["test"], criterion, device, class_names, pos_idx)
        print_metrics(metrics, "OCENA ZAMROŻONEGO MODELU BAZOWEGO (BEZ TRENINGU)")
        return

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(t_cfg["learning_rate"]), weight_decay=float(t_cfg["weight_decay"])
    )
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    max_epochs = int(t_cfg["max_epochs"])
    min_epochs = int(t_cfg["min_epochs"])
    patience = int(t_cfg["patience"])
    best_val_loss, best_epoch, no_improve = float("inf"), 1, 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []

    print(f"\n=== TRENING SIECI CNN (ETAP 1) | Seed: {seed} | Urządzenie: {device} ===")
    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc_pct": round(tr_acc, 2),
            "val_loss": round(va_loss, 6),
            "val_acc_pct": round(va_acc, 2),
        })

        tag = ""
        if va_loss < best_val_loss - 1e-6:
            best_val_loss, best_epoch, no_improve = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "seed": seed,
                    "image_size": image_size,
                    "model_config": m_cfg,
                    "flat_dim": model.flat_dim,
                    "class_names": class_names,
                    "best_epoch": best_epoch,
                    "state_dict": best_state,
                },
                ckpt_path,
            )
            tag = "  <-- najlepszy model"
        else:
            no_improve += 1

        print(
            f"  Epoka {epoch:02d}/{max_epochs:02d} | "
            f"Train: loss={tr_loss:.4f}, acc={tr_acc:6.2f}% | Val: loss={va_loss:.4f}, acc={va_acc:6.2f}%{tag}"
        )
        if epoch >= min_epochs and no_improve >= patience:
            print(f"[EARLY STOPPING] Zatrzymano po epoce {epoch} (najlepsza epoka: {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    with open(os.path.join(logs_dir, "training_history.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc_pct", "val_loss", "val_acc_pct"])
        writer.writeheader()
        writer.writerows(history)

    curves_path = os.path.join(logs_dir, "learning_curves.png")
    plot_learning_curves(history, best_epoch, curves_path)

    metrics = evaluate_test_set(model, loaders["test"], criterion, device, class_names, pos_idx)
    print_metrics(metrics, "WYNIKI KOŃCOWE NA ZBIORZE TESTOWYM")

    summary = {
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_model_path": os.path.relpath(ckpt_path, BASE_DIR),
        **metrics,
    }
    summary_path = os.path.join(logs_dir, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[ZAPISANO] Wagi modelu:    {os.path.relpath(ckpt_path, BASE_DIR)}")
    print(f"[ZAPISANO] Krzywe uczenia: {os.path.relpath(curves_path, BASE_DIR)}")
    print(f"[ZAPISANO] Raport JSON:    {os.path.relpath(summary_path, BASE_DIR)}")


if __name__ == "__main__":
    main()