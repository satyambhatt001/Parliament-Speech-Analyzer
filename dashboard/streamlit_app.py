"""Entry point for Streamlit Community Cloud.

The cloud build installs the dependencies listed next to its entry point, so this folder
carries a small requirements.txt with only what the dashboard needs (no PyTorch or
BERTopic, which the pipeline uses but the dashboard does not). It then runs the real
dashboard, ../app.py.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
