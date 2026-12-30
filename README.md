# Wyjaśnianie decyzji sieci neuronowych metodą CAV/TCAV w klasyfikacji syntetycznych obrazów histopatologicznych — Etap 1 (Wersja bazowa)

Repozytorium badawcze do pracy dyplomowej magisterskiej realizowanej na Uniwersytecie Zielonogórskim:
- **Temat (PL):** *Opracowanie i ocena metod wyjaśniania decyzji sieci neuronowych opartych na pojęciach interpretowalnych w klasyfikacji obrazów histopatologicznych*
- **Temat (EN):** *Development and Evaluation of Neural Network Decision Explanation Methods Based on Interpretable Concepts for Histopathological Image Classification*
- **Promotor:** dr hab. inż. Marek Kowal, prof. UZ
- **Zakres repozytorium (`v1.0-stage1-baseline`):** **Wyłącznie Etap 1** — weryfikacja bazowego potoku badawczego na czystych obrazach prostych, okrągłych komórek, autorskiej sieci splotowej `CustomHistologyCNN` (bez uśredniania `AdaptiveAvgPool2d`) oraz pojedynczym neuronie CAV dopinanym do zamrożonej sieci po warstwie `Flatten`.

---

## 1. Szybkie uruchomienie (bez wpisywania długich komend)

### Wariant A — Klikalny skrót w systemie Windows (zalecany)
1. Kliknij dwukrotnie plik **`URUCHOM.bat`** w głównym folderze repozytorium.
   *(Przy pierwszym uruchomieniu na nowym komputerze skrypt sam wykryje brak folderu `.venv` i zaproponuje automatyczne utworzenie środowiska wirtualnego oraz instalację bibliotek z `requirements.txt`).*
2. Wybierz opcję **`[1]`** (lub naciśnij `ENTER`), aby wykonać po kolei generowanie czystych obrazów, trening sieci CNN oraz analizę pojedynczym neuronem CAV.
3. Po wytrenowaniu sieci opcja **`[2]`** pozwala weryfikować sam zamrożony model i neuron CAV bez ponownego uczenia, a opcja **`[4]`** otwiera folder `logs/` z gotowymi wykresami PNG.

*(Ten sam przewodnik można uruchomić w PyCharm przyciskiem **Run** na pliku `run_stage1.py`).*

### Wariant B — Ręczne uruchomienie 3 kroków z terminala
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
# Opcjonalnie dla kart NVIDIA z CUDA 12.6 (na samym CPU ten wiersz można pominąć):
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)
pip install -r requirements.txt

python generator.py
python train.py
python cav.py
```

---

## 2. Cel i budowa Etapu 1 („kontrola pozytywna”)

W badaniach eksperymentalnych **kontrola pozytywna** polega na sprawdzeniu metody wyjaśniającej w prostym, kontrolowanym układzie, w którym **z góry wiadomo, jaka cecha różni obie klasy obrazów**. Pozwala to potwierdzić poprawność architektury sieci i sondy pojęciowej przed wprowadzeniem szumu, wahań wybarwienia czy artefaktów.

1. **Czyste obrazy komórek (`generator.py`):** dwuwarstwowy generator (matematyczny model sceny RGB odseparowany od renderera OpenCV) tworzy obrazy `128 × 128 px` na jednolitym różowym tle eozyny (`RGB: [245, 130, 195]`). Środki fioletowych, okrągłych jąder (`RGB: [75, 25, 105]`) losowane są z jednorodnego przestrzennego procesu Poissona ($\lambda = 40$ komórek/obraz, wspólny margines `14.0 px`). Klasy różnią się wyłącznie promieniem jąder:
   - `class_0_healthy` (zdrowa): małe jądra $3{,}5 \pm 0{,}5\text{ px}$ (`700` train / `150` val / `150` test),
   - `class_1_tumor` (chora): duże jądra $7{,}5 \pm 0{,}8\text{ px}$ (`700` train / `150` val / `150` test).
   Osobno tworzony jest pomocniczy zbiór pojęcia wielkości komórek (`concepts/`): po `100` obrazów małych (`3.0 ± 0.4 px`) i dużych jąder (`8.0 ± 0.7 px`). Rzeczywiste pokrycie powierzchni jądrami liczone jest na masce binarnej `cv2.LINE_8` (bez nadmiarowej obwódki antyaliasingu `LINE_AA`).
2. **Sieć splotowa bez uśredniania GAP (`model.py` + `train.py`):** 4 bloki `Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)` (`32 → 64 → 128 → 64`), bezpośrednie spłaszczenie `Flatten` do wektora $h \in \mathbb{R}^{4096}$ oraz głowa MLP (`4096 → 32 → 2`). Sieć uczy się wyłącznie na `train`/`val` bez dostępu do `concepts/`.
3. **Pojedynczy neuron CAV na zamrożonej sieci (`cav.py`):** przy zamrożonych wagach sieci CNN po warstwie `Flatten` dopinany jest jeden neuron liniowy $z_{\text{CAV}}(h) = w^\top h + b$ (`Sigmoid` lub przeskalowany `Tanh` wokół progu `0.5`, podział pojęć `80% train / 20% val`). Wpływ pojęcia $v_C = w / \|w\|_2$ na decyzję klasyfikatora mierzony jest przez pochodną kierunkową różnicy logitów $\nabla_h (z_1 - z_0)$ w `float64` i weryfikowany testem permutacyjnym na $K = 100$ losowo przetasowanych etykietach.

---

## 3. Struktura plików

| Plik | Rola w projekcie |
| :--- | :--- |
| **`URUCHOM.bat`** / **`run_stage1.py`** | Klikalny przewodnik uruchamiający 3 kroki Etapu 1 i podsumowujący wyniki. |
| **`config.json`** | Deklaratywna konfiguracja parametrów generatora, sieci CNN i sondy CAV (`seed = 42`). |
| **`generator.py`** | Dwuwarstwowy generator czystych obrazów oraz zbioru pojęcia wielkości komórek. |
| **`model.py`** | Architektura `CustomHistologyCNN` bez `AdaptiveAvgPool2d` (`Flatten = 4096`). |
| **`train.py`** | Trening sieci CNN z *Early Stoppingiem* oraz tryb weryfikacji `--eval-only`. |
| **`cav.py`** | Pojedynczy neuron CAV na zamrożonej sieci, wskaźnik TCAV i test permutacyjny. |
| **`logs/`** | Raporty JSON/CSV oraz 3 wykresy PNG wygenerowane w przebiegu bazowym. |

---

## 4. Wyniki przebiegu bazowego (`seed = 42`, $\lambda = 40$)

Poniższa tabela przedstawia wskaźniki uzyskane dla domyślnej konfiguracji `config.json` (przy zmianie ziarna losowości lub parametrów rozkładu wartości liczbowe mogą ulegać niewielkim wahaniom):

| Wskaźnik | Wynik (`seed = 42`) | Interpretacja merytoryczna |
| :--- | :---: | :--- |
| **Skuteczność sieci CNN (`test`)** | **`100.0%`** (`300/300`) | W przebiegu bazowym (optymalna epoka: `13`) model poprawnie sklasyfikował po `150/150` próbek obu klas na czystym tle. |
| **1. Trafność neuronu CAV (walidacja 20%)** | **`100.0%`** (`40/40`) | Pojedynczy neuron po `Flatten` rozdzielił małe i duże jądra na nieznanych próbkach walidacyjnych. |
| **2. Odpowiedź neuronu CAV na zbiorze `test`** | **`1.00` vs `0.00`** | Średnia aktywacja neuronu wyniosła `1.00` dla klasy chorej oraz `0.00` dla klasy zdrowej (próg `0.50`). |
| **3. Wrażliwość kierunkowa (`TCAV_Q`)** | **`100.0%`** (`150/150`) | Dla wszystkich badanych obrazów klasy chorej przesunięcie cech w stronę pojęcia „duże jądra” wzmacniało ocenę klasy chorobowej. |
| **4. Zgodność kierunkowa (`cos`) i test losowy** | **`+0.353`** (`p = 0.0099`) | Wynik istotny statystycznie względem 100 prób na przetasowanych etykietach (średnia tła losowego: `+0.000`). |
| **5. Udział w podprzestrzeni głowy 32D** | **`72.8%`** (`cos_max = 0.485`) | Wyznaczony cosinus osiągnął `72.8%` teoretycznego maksimum wynikającego z 32-neuronowego przewężenia głowy MLP. |

### Wykresy generowane w katalogu `logs/`
1. **`preview.png`** — podgląd czystych obrazów obu klas oraz pary pojęć małych i dużych komórek.
   ![Podgląd obrazów Etapu 1](logs/preview.png)
2. **`learning_curves.png`** — przebieg funkcji straty i dokładności sieci CNN podczas treningu (zatrzymanie po 18. epoce, optimum w 13. epoce).
   ![Krzywe uczenia Etapu 1](logs/learning_curves.png)
3. **`cav_positive_control_cell_size.png`** — rozdzielenie odpowiedzi pojedynczego neuronu CAV wokół progu `0.5` oraz wynik `+0.353` na tle 100 prób permutacyjnych.
   ![Wynik analizy CAV Etapu 1](logs/cav_positive_control_cell_size.png)