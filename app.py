#!/usr/bin/env python3
"""
Football Through Data - Web Dashboard Launcher
Forwarder to app/app.py for standard root execution:
    streamlit run app.py
or
    streamlit run app/app.py
"""
import runpy
from pathlib import Path

target_app = Path(__file__).resolve().parent / "app" / "app.py"
runpy.run_path(str(target_app), run_name="__main__")
