@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"

echo ================================================================================
echo   ETAP 1 - WERYFIKACJA BAZOWEGO MODELU CNN ORAZ POJEDYNCZEGO NEURONU CAV
echo   Uniwersytet Zielonogorski - Praca dyplomowa magisterska
echo ================================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_stage1.py
    goto :koniec
)

echo [INFORMACJA] Nie wykryto lokalnego srodowiska .venv.
echo   [1] Utworz automatycznie .venv i zainstaluj biblioteki z requirements.txt [ZALECANE]
echo   [2] Uruchom na globalnym interpreterze Python
echo   [0] Zakoncz
echo.
set /p WYBOR="Twoj wybor [1 / 2 / 0, ENTER = 1]: "
if "%WYBOR%"=="" set WYBOR=1
if "%WYBOR%"=="0" exit /b 0

if "%WYBOR%"=="1" (
    python -m venv .venv
    if errorlevel 1 (
        echo [BLAD] Nie udalo sie utworzyc .venv. Wymagany jest Python 3.11+.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    ".venv\Scripts\python.exe" run_stage1.py
    goto :koniec
)

if "%WYBOR%"=="2" (
    python run_stage1.py
)

:koniec
if errorlevel 1 pause