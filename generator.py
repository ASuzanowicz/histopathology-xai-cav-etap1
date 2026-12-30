"""
generator.py
Uproszczony, dwuwarstwowy generator czystych obrazów syntetycznych dla Etapu 1:
- Warstwa 1 (Model sceny RGB, bez OpenCV): NucleusSpec + SlideSceneModel + proces Poissona.
- Warstwa 2 (Renderer OpenCV): rysowanie kół z wygładzaniem krawędzi (LINE_AA) oraz równoległy
  pomiar dokładnego pokrycia powierzchni maską binarną bez antyaliasingu (LINE_8).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
STREAM_SCENE = 10


# =============================================================================
# 1. WARSTWA PIERWSZA: MATEMATYCZNY MODEL SCENY W PRZESTRZENI RGB (BEZ OPENCV)
# =============================================================================

@dataclass(frozen=True)
class NucleusSpec:
    x: float
    y: float
    radius: float
    color_rgb: Tuple[int, int, int]


@dataclass
class SlideSceneModel:
    width: int
    height: int
    global_margin_px: float
    background_rgb: Tuple[int, int, int]
    poisson_lambda: float
    nuclei: List[NucleusSpec] = field(default_factory=list)


def validate_shared_margin(gen_cfg: Dict[str, Any]) -> float:
    """Wymusza wspólny margines od krawędzi dla wszystkich klas i pojęć."""
    configured = float(gen_cfg["global_margin_px"])
    pair = gen_cfg["concept_pair"]
    specs = [*gen_cfg["classes"], pair["negative"], pair["positive"]]
    min_safe = max(math.ceil(float(s["mean_radius"]) + 2.5 * float(s["std_radius"]) + 2.0) for s in specs)
    return float(max(configured, min_safe))


def build_clean_scene(
    image_size: int,
    margin_px: float,
    bg_rgb: Tuple[int, int, int],
    nucleus_rgb: Tuple[int, int, int],
    poisson_lambda: float,
    mean_radius: float,
    std_radius: float,
    rng: np.random.Generator,
) -> SlideSceneModel:
    """Losuje liczbę i środki komórek z procesu Poissona (CSR) oraz ich promienie."""
    count = int(rng.poisson(lam=poisson_lambda))
    nuclei: List[NucleusSpec] = []

    if count > 0:
        xs = rng.uniform(margin_px, image_size - margin_px, size=count)
        ys = rng.uniform(margin_px, image_size - margin_px, size=count)
        for cx, cy in zip(xs.tolist(), ys.tolist()):
            radius = max(1.5, float(rng.normal(mean_radius, std_radius)))
            nuclei.append(NucleusSpec(x=cx, y=cy, radius=radius, color_rgb=nucleus_rgb))

    return SlideSceneModel(
        width=image_size,
        height=image_size,
        global_margin_px=margin_px,
        background_rgb=bg_rgb,
        poisson_lambda=poisson_lambda,
        nuclei=nuclei,
    )


# =============================================================================
# 2. WARSTWA DRUGA: RASTERYZACJA OPENCV (LINE_AA) + MASKA POKRYCIA (LINE_8)
# =============================================================================

def render_scene_rgb(scene: SlideSceneModel) -> Tuple[np.ndarray, float, float]:
    """Renderuje obraz RGB i wyznacza dokładny udział powierzchni jąder na masce binarnej."""
    clean_bg = np.full((scene.height, scene.width, 3), scene.background_rgb, dtype=np.uint8)
    canvas = clean_bg.copy()
    exact_mask = np.zeros((scene.height, scene.width), dtype=np.uint8)

    for nuc in scene.nuclei:
        center = (int(round(nuc.x)), int(round(nuc.y)))
        r_px = max(1, int(round(nuc.radius)))
        axes = (r_px, r_px)
        cv2.ellipse(canvas, center, axes, 0.0, 0, 360, nuc.color_rgb, thickness=-1, lineType=cv2.LINE_AA)
        cv2.ellipse(exact_mask, center, axes, 0.0, 0, 360, 1, thickness=-1, lineType=cv2.LINE_8)

    exact_cov = float(exact_mask.mean())
    aa_cov = float(np.any(canvas != clean_bg, axis=-1).mean())
    return canvas, exact_cov, aa_cov


def save_png_rgb(img_rgb: np.ndarray, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(out_path, img_bgr):
        raise IOError(f"Nie udało się zapisać obrazu PNG: {out_path}")


# =============================================================================
# 3. GENEROWANIE ZBIORÓW KLASYFIKACYJNYCH, POJĘĆ CAV, PODGLĄDU I MANIFESTU
# =============================================================================

def run_generation(cfg: Dict[str, Any]) -> None:
    seed = int(cfg["seed"])
    datasets_dir = os.path.join(BASE_DIR, cfg["paths"]["datasets_dir"])
    logs_dir = os.path.join(BASE_DIR, cfg["paths"]["logs_dir"])
    g = cfg["generator"]

    image_size = int(g["image_size"])
    margin_px = validate_shared_margin(g)
    bg_rgb = tuple(int(c) for c in g["background_rgb"])
    hem_rgb = tuple(int(c) for c in g["hematoxylin_rgb"])
    lam = float(g["poisson_lambda"])

    print(
        f"\n=== GENERATOR ETAPU 1 | Seed: {seed} | Obraz: {image_size}x{image_size} | "
        f"Margines: {margin_px:.1f} px | Proces Poissona (lambda={lam}) ==="
    )

    split_ids = {"train": 0, "val": 1, "test": 2}
    stats: Dict[str, Any] = {}
    sample_scenes: List[Dict[str, Any]] = []

    # 1. Zbiory klasyfikacyjne (train, val, test)
    for split_name, count in g["splits_per_class"].items():
        s_id = split_ids[split_name]
        for cls_idx, cls_cfg in enumerate(g["classes"]):
            cls_name = cls_cfg["name"]
            covs_exact, covs_aa = [], []

            for i in tqdm(range(int(count)), desc=f"Klasyfikacja | {split_name:5s} | {cls_name}"):
                rng = np.random.default_rng([seed, STREAM_SCENE, 0, s_id, cls_idx, i])
                scene = build_clean_scene(
                    image_size, margin_px, bg_rgb, hem_rgb, lam,
                    float(cls_cfg["mean_radius"]), float(cls_cfg["std_radius"]), rng,
                )
                img_rgb, c_ex, c_aa = render_scene_rgb(scene)
                save_png_rgb(
                    img_rgb,
                    os.path.join(datasets_dir, "classification", split_name, cls_name, f"img_{i:04d}.png"),
                )
                covs_exact.append(c_ex)
                covs_aa.append(c_aa)

                if split_name == "train" and i == 0:
                    sample_scenes.append({"subset": f"{split_name}/{cls_name}", "scene": asdict(scene)})

            stats[f"{split_name}/{cls_name}"] = {
                "count": int(count),
                "coverage_exact_mean": round(float(np.mean(covs_exact)), 4),
                "coverage_exact_std": round(float(np.std(covs_exact)), 4),
                "coverage_aa_footprint_mean": round(float(np.mean(covs_aa)), 4),
            }

    # 2. Pomocniczy zbiór pojęciowy CAV (małe vs duże komórki)
    n_concept = int(g["concept_count_per_set"])
    pair = g["concept_pair"]
    for side_idx, side_key in enumerate(("negative", "positive")):
        c_cfg = pair[side_key]
        c_name = c_cfg["name"]
        covs_exact, covs_aa = [], []

        for i in tqdm(range(n_concept), desc=f"Pojęcia CAV  | {c_name}"):
            rng = np.random.default_rng([seed, STREAM_SCENE, 1, 0, side_idx, i])
            scene = build_clean_scene(
                image_size, margin_px, bg_rgb, hem_rgb, lam,
                float(c_cfg["mean_radius"]), float(c_cfg["std_radius"]), rng,
            )
            img_rgb, c_ex, c_aa = render_scene_rgb(scene)
            save_png_rgb(img_rgb, os.path.join(datasets_dir, "concepts", c_name, f"concept_{i:04d}.png"))
            covs_exact.append(c_ex)
            covs_aa.append(c_aa)

        stats[f"concepts/{c_name}"] = {
            "count": n_concept,
            "coverage_exact_mean": round(float(np.mean(covs_exact)), 4),
            "coverage_exact_std": round(float(np.std(covs_exact)), 4),
            "coverage_aa_footprint_mean": round(float(np.mean(covs_aa)), 4),
        }

    # 3. Siatka podglądowa 2x2 i zapis manifestu
    c0, c1 = g["classes"][0]["name"], g["classes"][1]["name"]
    neg_n, pos_n = pair["negative"]["name"], pair["positive"]["name"]
    samples = [
        (f"Train: {c0}", os.path.join(datasets_dir, "classification", "train", c0, "img_0000.png")),
        (f"Train: {c1}", os.path.join(datasets_dir, "classification", "train", c1, "img_0000.png")),
        (f"Pojęcie (-): {neg_n}", os.path.join(datasets_dir, "concepts", neg_n, "concept_0000.png")),
        (f"Pojęcie (+): {pos_n}", os.path.join(datasets_dir, "concepts", pos_n, "concept_0000.png")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, (title, pth) in zip(axes.flat, samples):
        ax.imshow(cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    plt.tight_layout()

    preview_path = os.path.join(datasets_dir, "preview.png")
    plt.savefig(preview_path, dpi=150)
    plt.close(fig)

    os.makedirs(logs_dir, exist_ok=True)
    shutil.copy2(preview_path, os.path.join(logs_dir, "preview.png"))

    cov0 = stats[f"train/{c0}"]["coverage_exact_mean"]
    cov1 = stats[f"train/{c1}"]["coverage_exact_mean"]
    manifest = {
        "stage": "Stage1_clean_simple_cells",
        "seed": seed,
        "effective_global_margin_px": margin_px,
        "coverage_metric": "exact_binary_mask_LINE_8",
        "train_coverage_exact_ratio_class1_to_class0": round(cov1 / max(cov0, 1e-9), 3),
        "config_snapshot": cfg,
        "summary_stats": stats,
        "sample_scenes": sample_scenes,
    }
    manifest_path = os.path.join(datasets_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n=== POKRYCIE OBRAZÓW JĄDRAMI (MASKA BINARNA LINE_8) ===")
    for k, v in stats.items():
        print(
            f"  {k:32s} | n={v['count']:3d} | "
            f"dokładne: {v['coverage_exact_mean']*100:5.2f}% ± {v['coverage_exact_std']*100:4.2f}% "
            f"(z obwódką AA: {v['coverage_aa_footprint_mean']*100:5.2f}%)"
        )
    print(f"\n[ZAPISANO] Manifest: {os.path.relpath(manifest_path, BASE_DIR)}")
    print(f"[ZAPISANO] Podgląd:  logs/preview.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator czystych obrazów komórek (Etap 1).")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    run_generation(cfg)


if __name__ == "__main__":
    main()