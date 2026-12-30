"""
run_stage1.py
Prosty przewodnik interaktywny wyłącznie dla Etapu 1 pracy magisterskiej.
Wyjaśnia budowę eksperymentu bazowego i uruchamia po kolei generator.py, train.py oraz cav.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Sequence, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = sys.executable


def abs_path(rel: str) -> str:
    return os.path.join(BASE_DIR, rel)


def load_json(rel: str) -> Any:
    p = abs_path(rel)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def run_cmd(title: str, script: str, args: Sequence[str] = ()) -> int:
    print(f"\n>>> {title}")
    print(f"    Komenda: python {script} {' '.join(args)}".rstrip() + "\n")
    return subprocess.run([PYTHON_EXE, abs_path(script), *args], cwd=BASE_DIR).returncode


def check_state() -> Tuple[bool, bool]:
    has_data = os.path.isdir(abs_path(os.path.join("datasets", "classification", "test")))
    has_model = os.path.exists(abs_path(os.path.join("models", "custom_cnn_best.pth")))
    return has_data, has_model


def show_summary() -> None:
    tr = load_json(os.path.join("logs", "training_summary.json"))
    cv = load_json(os.path.join("logs", "cav_summary.json"))
    if not tr and not cv:
        print("\n  [INFO] Brak wyników — uruchom najpierw opcję [1].")
        return

    print("\n" + "=" * 82)
    print("  PODSUMOWANIE WYNIKÓW ETAPU 1")
    print("-" * 82)
    if tr:
        print(
            f"  Sieć CNN (zbiór testowy): dokładność = {tr['test_acc_pct']}% "
            f"(epoka: {tr['best_epoch']}, macierz pomyłek: {tr['confusion_matrix']})"
        )
    if cv:
        print(f"  Neuron CAV ({cv['activation'].upper()}, obrazy użyte: {cv['target_test_used']}):")
        print(f"    - Trafność walidacyjna sondy (20%): {cv['probe_val_acc_pct']}%")
        print(
            f"    - Odpowiedź na zbiorze testowym:    chora = {cv['mean_p_cav_on_test_target']:.2f} | "
            f"zdrowa = {cv['mean_p_cav_on_test_other']:.2f}"
        )
        print(f"    - Wrażliwość kierunkowa TCAV_Q:     {cv['tcav_q_pct']}%")
        print(
            f"    - Zgodność kierunkowa (cosinus):    {cv['mean_cos_grad_delta_vc']:+.3f} "
            f"(losowe tło: {cv['perm_cos_mean']:+.3f}, p = {cv['empirical_p_value']})"
        )
        print(
            f"    - Udział w podprzestrzeni 32D:      {cv['relative_cos_to_max']*100:.1f}% "
            f"(cos_max = {cv['theoretical_cos_max']})"
        )
    print("=" * 82)


def main() -> None:
    while True:
        has_data, has_model = check_state()
        print("\n" + "=" * 82)
        print("  ETAP 1 — CZYSTE KOMÓRKI, SIEĆ CNN BEZ GAP ORAZ POJEDYNCZY NEURON CAV")
        print("  Praca magisterska | Promotor: dr hab. inż. Marek Kowal, prof. UZ")
        print("-" * 82)
        print("  1. generator.py -> czyste obrazy 128x128 (małe 3.5 px vs duże 7.5 px jądra)")
        print("  2. train.py     -> trening sieci CustomHistologyCNN (Flatten = 4096)")
        print("  3. cav.py       -> 1 neuron liniowy CAV na zamrożonej sieci + 100 prób losowych")
        print("-" * 82)
        print(
            f"  Stan na dysku: Obrazy = {'GOTOWE' if has_data else 'BRAK'} | "
            f"Model CNN = {'GOTOWY' if has_model else 'BRAK'}"
        )
        print("-" * 82)

        default_ch = "2" if (has_data and has_model) else "1"
        print("  [1] Uruchom pełny Etap 1 od początku (Obrazy -> Trening CNN -> Neuron CAV)")
        print("  [2] Sprawdź samą zamrożoną sieć i neuron CAV (BEZ ponownego treningu CNN)")
        print("  [3] Porównaj funkcję aktywacji Sigmoid vs Tanh w pojedynczym neuronie CAV")
        print("  [4] Pokaż podsumowanie wyników i otwórz folder z wykresami (logs/)")
        print("  [0] Zakończ")
        print("-" * 82)

        ch = input(f"  Wybierz opcję [0-4, ENTER = {default_ch}]: ").strip() or default_ch
        if ch == "0":
            break
        elif ch == "1":
            if run_cmd("Krok 1/3 — Generowanie czystych obrazów i pojęć", "generator.py") == 0:
                if run_cmd("Krok 2/3 — Trening sieci CustomHistologyCNN", "train.py") == 0:
                    if run_cmd("Krok 3/3 — Pojedynczy neuron CAV na zamrożonej sieci", "cav.py") == 0:
                        show_summary()
            input("\nNaciśnij ENTER, aby wrócić do menu...")
        elif ch == "2":
            if not (has_data and has_model):
                print("\n  [INFO] Najpierw wygeneruj obrazy i wytrenuj model za pomocą opcji [1].")
            else:
                if run_cmd("Krok 1/2 — Ocena zamrożonej sieci CNN na zbiorze testowym", "train.py", ["--eval-only"]) == 0:
                    if run_cmd("Krok 2/2 — Pojedynczy neuron CAV na zamrożonej sieci", "cav.py") == 0:
                        show_summary()
            input("\nNaciśnij ENTER, aby wrócić do menu...")
        elif ch == "3":
            if not (has_data and has_model):
                print("\n  [INFO] Najpierw uruchom pełny Etap 1 (opcja [1]).")
            else:
                run_cmd("Wariant A — Neuron CAV z aktywacją SIGMOID", "cav.py", ["--activation", "sigmoid"])
                run_cmd("Wariant B — Neuron CAV z aktywacją TANH", "cav.py", ["--activation", "tanh", "--tag", "tanh_check"])
            input("\nNaciśnij ENTER, aby wrócić do menu...")
        elif ch == "4":
            show_summary()
            logs_p = abs_path("logs")
            os.makedirs(logs_p, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(logs_p)  # type: ignore[attr-defined]
            input("\nNaciśnij ENTER, aby wrócić do menu...")


if __name__ == "__main__":
    main()
