#!/bin/bash
echo "============================================"
echo "  RetailPulse - Setup Script (Mac/Linux)"
echo "============================================"
echo

echo "[1/4] Creating virtual environment..."
python3 -m venv venv || { echo "ERROR: Python 3 not found."; exit 1; }

echo "[2/4] Activating virtual environment..."
source venv/bin/activate

echo "[3/4] Installing dependencies (this may take 5-10 minutes)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[4/4] Running pipeline..."
python run_pipeline.py

echo
echo "============================================"
echo "  Setup complete! Launching dashboard..."
echo "============================================"
streamlit run src/dashboard/app.py
