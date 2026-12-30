"""
cav.py
Nieinwazyjna analiza CAV / TCAV na zamrożonej sieci CustomHistologyCNN (Etap 1):
- Pojedynczy neuron liniowy dopięty po warstwie Flatten (4096D), z aktywacją Sigmoid lub Tanh (próg 0.5).
- Podział zbioru pojęć 80% trening / 20% walidacja.
- Pochodne kierunkowe różnicy logitów ∇_h (z_1 - z_0) w podwójnej precyzji float64.
- Górna granica zgodności cos_max w 32-wymiarowej podprzestrzeni głowy MLP (SVD macierzy W_1).
- Test permutacyjny na K = 100 kontrolnych neuronach uczonych na przetasowanych etykietach.
"""

from __future__ import annotations

import argparse
import json
import os
from glob import glob
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model import CustomHistologyCNN
from train import DEFAULT_CONFIG_PATH, get_transform, set_seed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class SingleNeuronCAVProbe(nn.Module):
    """Pojedynczy neuron po Flatten: z(h) = w^T h + b (wspólna granica p = 0.5 <=> w^T h + b = 0)."""

    def __init__(self, in_dim: int, activation: str = "sigmoid") -> None:
        super().__init__()
        if activation not in ("sigmoid", "tanh"):
            raise ValueError("Dozwolone aktywacje: 'sigmoid' lub 'tanh'.")
        self.linear = nn.Linear(in_dim, 1, bias=True)
        self.activation = activation

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h).squeeze(-1)

    def prob(self, h: torch.Tensor) -> torch.Tensor:
        z = self.logit(h)
        return torch.sigmoid(z) if self.activation == "sigmoid" else 0.5 * (torch.tanh(z) + 1.0)

    def unit_cav(self) -> torch.Tensor:
        w = self.linear.weight.detach().squeeze(0)
        return w / torch.linalg.norm(w, ord=2).clamp_min(1e-12)


@torch.no_grad()
def extract_flatten_from_dir(
    model: CustomHistologyCNN, folder: str, image_size: int, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    model.eval()
    tf = get_transform(image_size)
    paths = sorted(glob(os.path.join(folder, "*.png")))
    if not paths:
        raise FileNotFoundError(f"Brak obrazów PNG w katalogu: {folder}")

    chunks: List[torch.Tensor] = []
    for i in range(0, len(paths), batch_size):
        tensors = []
        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                tensors.append(tf(im.convert("RGB")))
        chunks.append(model.extract_flatten(torch.stack(tensors, dim=0).to(device)))
    return torch.cat(chunks, dim=0)


def split_concepts(
    h_neg: torch.Tensor, h_pos: torch.Tensor, train_ratio: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    i_neg = torch.randperm(h_neg.size(0), generator=gen).to(h_neg.device)
    i_pos = torch.randperm(h_pos.size(0), generator=gen).to(h_pos.device)

    n_neg = max(1, int(train_ratio * h_neg.size(0)))
    n_pos = max(1, int(train_ratio * h_pos.size(0)))

    X_tr = torch.cat([h_neg[i_neg[:n_neg]], h_pos[i_pos[:n_pos]]], dim=0)
    y_tr = torch.cat([torch.zeros(n_neg, device=h_neg.device), torch.ones(n_pos, device=h_pos.device)])
    X_va = torch.cat([h_neg[i_neg[n_neg:]], h_pos[i_pos[n_pos:]]], dim=0)
    y_va = torch.cat([
        torch.zeros(h_neg.size(0) - n_neg, device=h_neg.device),
        torch.ones(h_pos.size(0) - n_pos, device=h_pos.device),
    ])
    return X_tr, y_tr, X_va, y_va


def train_probe_and_permutations(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    activation: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    num_perms: int,
    seed: int,
) -> Tuple[SingleNeuronCAVProbe, float, float, torch.Tensor]:
    scale = 1.0 if activation == "sigmoid" else 2.0

    # 1. Właściwy pojedynczy neuron CAV
    torch.manual_seed(seed)
    probe = SingleNeuronCAVProbe(X_tr.size(1), activation=activation).to(X_tr.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(scale * probe.logit(X_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = float(((probe.prob(X_tr) >= 0.5).float() == y_tr).float().mean().item() * 100.0)
        va_acc = float(((probe.prob(X_va) >= 0.5).float() == y_va).float().mean().item() * 100.0)

    # 2. Równoległy test permutacyjny (K = 100 sond na przetasowanych etykietach)
    gen = torch.Generator().manual_seed(seed + 999)
    y_cpu = y_tr.detach().cpu()
    Y_perm = torch.stack([y_cpu[torch.randperm(X_tr.size(0), generator=gen)] for _ in range(num_perms)], dim=1).to(X_tr.device)

    torch.manual_seed(seed + 1999)
    null_probes = nn.Linear(X_tr.size(1), num_perms, bias=True).to(X_tr.device)
    opt_null = torch.optim.AdamW(null_probes.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt_null.zero_grad()
        loss_null = F.binary_cross_entropy_with_logits(scale * null_probes(X_tr), Y_perm) * num_perms
        loss_null.backward()
        opt_null.step()

    with torch.no_grad():
        W_p = null_probes.weight.detach()
        V_perm = (W_p / torch.linalg.norm(W_p, ord=2, dim=1, keepdim=True).clamp_min(1e-12)).double()

    return probe, tr_acc, va_acc, V_perm


def compute_subspace_and_gradients(
    model: CustomHistologyCNN, h_target_all: torch.Tensor, target_class: int
) -> Tuple[torch.Tensor, int, torch.Tensor, int, int]:
    """Wyznacza bazę podprzestrzeni W_1 (SVD) oraz gradienty różnicy logitów w float64."""
    W1 = model.get_first_head_weight().double()
    _, S, Vh = torch.linalg.svd(W1, full_matrices=False)
    tol = float(S.max().item()) * max(W1.shape) * torch.finfo(torch.float64).eps
    rank = int((S > tol).sum().item())
    V_basis = Vh[:rank]

    model_f64 = model.double().eval()
    try:
        with torch.no_grad():
            preds = model_f64.forward_from_flatten(h_target_all.double()).argmax(dim=1)
            mask = preds == target_class

        n_total = int(h_target_all.size(0))
        n_correct = int(mask.sum().item())
        if n_correct == 0:
            raise RuntimeError("Model nie sklasyfikował poprawnie żadnego obrazu klasy docelowej.")

        with torch.enable_grad():
            h_used = h_target_all[mask].detach().double().requires_grad_(True)
            logits = model_f64.forward_from_flatten(h_used)
            delta_z = logits[:, target_class] - logits[:, 1 - target_class]
            delta_z.sum().backward()
        grad_delta = h_used.grad.detach()
    finally:
        model.float()

    return V_basis, rank, grad_delta, n_total, n_correct


def save_cav_plot(
    p_other: np.ndarray,
    p_target: np.ndarray,
    other_label: str,
    target_label: str,
    mean_cos: float,
    perm_cosines: np.ndarray,
    activation: str,
    pair_name: str,
    pos_name: str,
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    bins_p = np.linspace(0.0, 1.0, 26)
    ax1.hist(p_other, bins=bins_p, alpha=0.75, label=f"Klasa zdrowa ({other_label})", color="#3b82f6")
    ax1.hist(p_target, bins=bins_p, alpha=0.75, label=f"Klasa chora ({target_label})", color="#ef4444")
    ax1.axvline(0.5, color="black", linestyle="--", linewidth=2, label="Próg decyzyjny 0.5")
    ax1.set_title(f"1. Odpowiedź pojedynczego neuronu CAV ({activation.upper()})", fontsize=10.5)
    ax1.set_xlabel("Aktywacja neuronu pojęcia (0 = małe jądra, 1 = duże jądra)")
    ax1.set_ylabel("Liczba obrazów testowych")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5)

    low = min(float(np.min(perm_cosines)), -0.12, mean_cos) - 0.04
    high = max(float(np.max(perm_cosines)), mean_cos, 0.35) + 0.05
    ax2.hist(
        perm_cosines,
        bins=np.linspace(low, high, 30),
        alpha=0.65,
        color="#94a3b8",
        edgecolor="#475569",
        label=f"Losowo przetasowane etykiety (K={len(perm_cosines)})",
    )
    ax2.axvline(0.0, color="black", linestyle=":", linewidth=1.2, label="Brak związku (0.0)")
    ax2.axvline(mean_cos, color="#059669", linewidth=2.8, label=f"Pojęcie: {pos_name} ({mean_cos:+.3f})")
    ax2.set_title(f"2. Zgodność pojęcia z decyzją CNN vs losowe tło\n[{pair_name}]", fontsize=10.5)
    ax2.set_xlabel("Średni cosinus zgodności kierunkowej")
    ax2.set_ylabel("Liczba prób losowych")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza pojedynczym neuronem CAV na zamrożonej sieci (Etap 1).")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--activation", choices=["sigmoid", "tanh"], default=None)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    set_seed(seed)

    datasets_dir = os.path.join(BASE_DIR, cfg["paths"]["datasets_dir"])
    logs_dir = os.path.join(BASE_DIR, cfg["paths"]["logs_dir"])
    ckpt_path = os.path.join(BASE_DIR, cfg["paths"]["models_dir"], cfg["paths"]["best_model_name"])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Brak wytrenowanego modelu: {ckpt_path}. Uruchom najpierw train.py.")

    cav_cfg = cfg["cav"]
    activation = args.activation or cav_cfg["activation"]
    target_cls = int(cav_cfg["target_class_index"])
    other_cls = 1 - target_cls
    num_perms = int(cav_cfg["num_permutations"])
    suffix = f"_{args.tag.strip()}" if args.tag.strip() else ""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    image_size = int(ckpt["image_size"])
    class_names: List[str] = ckpt["class_names"]
    m_cfg = ckpt["model_config"]

    model = CustomHistologyCNN(
        image_size=image_size,
        conv_channels=m_cfg["conv_channels"],
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_classes=len(class_names),
        dropout_p=float(m_cfg["dropout_p"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    test_root = os.path.join(datasets_dir, "classification", "test")
    h_target = extract_flatten_from_dir(model, os.path.join(test_root, class_names[target_cls]), image_size, device)
    h_other = extract_flatten_from_dir(model, os.path.join(test_root, class_names[other_cls]), image_size, device)

    V_basis, rank, grad_delta, n_total, n_correct = compute_subspace_and_gradients(model, h_target, target_cls)
    grad_norms = torch.linalg.norm(grad_delta, ord=2, dim=1).clamp_min(1e-300)

    pair = cfg["generator"]["concept_pair"]
    pair_name = pair["pair_name"]
    neg_name, pos_name = pair["negative"]["name"], pair["positive"]["name"]

    h_neg = extract_flatten_from_dir(model, os.path.join(datasets_dir, "concepts", neg_name), image_size, device)
    h_pos = extract_flatten_from_dir(model, os.path.join(datasets_dir, "concepts", pos_name), image_size, device)
    X_tr, y_tr, X_va, y_va = split_concepts(h_neg, h_pos, float(cav_cfg["train_ratio"]), seed)

    probe, tr_acc, va_acc, V_perm = train_probe_and_permutations(
        X_tr, y_tr, X_va, y_va,
        activation=activation,
        epochs=int(cav_cfg["probe_epochs"]),
        lr=float(cav_cfg["probe_lr"]),
        weight_decay=float(cav_cfg["probe_weight_decay"]),
        num_perms=num_perms,
        seed=seed,
    )

    v_c = probe.unit_cav().double()
    with torch.no_grad():
        p_cav_target = probe.prob(h_target)
        p_cav_other = probe.prob(h_other)

        sens = grad_delta @ v_c
        tcav_q = float((sens > 0).double().mean().item() * 100.0)
        mean_cos = float((sens / grad_norms).mean().item())

        cos_max = float(torch.linalg.norm(V_basis @ v_c, ord=2).item())
        rel_cos = mean_cos / max(cos_max, 1e-12)

        perm_cos_mean_vec = ((grad_delta @ V_perm.T) / grad_norms.unsqueeze(1)).mean(dim=0)
        n_exceed = int((perm_cos_mean_vec.abs() >= abs(mean_cos)).sum().item())
        p_perm = (1.0 + n_exceed) / (num_perms + 1.0)

    plot_path = os.path.join(logs_dir, f"cav_{pair_name}{suffix}.png")
    save_cav_plot(
        p_cav_other.cpu().numpy(), p_cav_target.cpu().numpy(),
        class_names[other_cls], class_names[target_cls],
        mean_cos, perm_cos_mean_vec.cpu().numpy(),
        activation, pair_name, pos_name, plot_path,
    )

    report = {
        "pair_name": pair_name,
        "activation": activation,
        "seed": seed,
        "concept_split": {"train": int(X_tr.size(0)), "val": int(X_va.size(0))},
        "probe_train_acc_pct": round(tr_acc, 2),
        "probe_val_acc_pct": round(va_acc, 2),
        "target_test_used": f"{n_correct}/{n_total}",
        "mean_p_cav_on_test_target": round(float(p_cav_target.mean().item()), 4),
        "mean_p_cav_on_test_other": round(float(p_cav_other.mean().item()), 4),
        "tcav_q_pct": round(tcav_q, 2),
        "mean_cos_grad_delta_vc": round(mean_cos, 4),
        "head_subspace_rank": rank,
        "theoretical_cos_max": round(cos_max, 4),
        "relative_cos_to_max": round(rel_cos, 4),
        "perm_cos_mean": round(float(perm_cos_mean_vec.mean().item()), 4),
        "empirical_p_value": round(p_perm, 6),
        "plot_path": os.path.relpath(plot_path, BASE_DIR),
    }

    os.makedirs(logs_dir, exist_ok=True)
    summary_path = os.path.join(logs_dir, f"cav_summary{suffix}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    sig_txt = "TAK (istotne statystycznie)" if p_perm < 0.05 else "NIE (poziom losowy)"
    print(f"\n=== ANALIZA POJEDYNCZYM NEURONEM CAV (D = {model.flat_dim}, głowa = {rank}D, {activation.upper()}) ===")
    print(f"  Poprawnie sklasyfikowane obrazy klasy docelowej: {n_correct}/{n_total}")
    print(f"  1. Trafność neuronu CAV (walidacja 20%):         {va_acc:.1f}%")
    print(
        f"  2. Aktywacja na zbiorze testowym:                "
        f"chora = {p_cav_target.mean().item():.2f} | zdrowa = {p_cav_other.mean().item():.2f} (próg 0.50)"
    )
    print(f"  3. Udział obrazów z dodatnim wpływem (TCAV_Q):   {tcav_q:.1f}%")
    print(
        f"  4. Zgodność kierunkowa z decyzją sieci CNN:      "
        f"cos = {mean_cos:+.3f} (tło losowe: {perm_cos_mean_vec.mean().item():+.3f}, p = {p_perm:.4f}) -> {sig_txt}"
    )
    print(f"  5. Udział w 32-wymiarowej podprzestrzeni głowy:  {rel_cos * 100:.1f}% (cos_max = {cos_max:.3f})")
    print(f"\n[ZAPISANO] Wykres:      {os.path.relpath(plot_path, BASE_DIR)}")
    print(f"[ZAPISANO] Raport JSON: {os.path.relpath(summary_path, BASE_DIR)}")


if __name__ == "__main__":
    main()