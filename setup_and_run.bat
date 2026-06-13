@echo off
echo ============================================
echo   RetailPulse - Setup Script (Windows)
echo ============================================
echo.

echo [1/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+ from python.org
    pause
    exit /b 1
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Installing dependencies (this may take 5-10 minutes)...
pip install --upgrade pip
pip install -r requirements.txt

echo [4/4] Running pipeline...
python run_pipeline.py

echo.
echo ============================================
echo   Setup complete! Launching dashboard...
echo ============================================
streamlit run src/dashboard/app.py
