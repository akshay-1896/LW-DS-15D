import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
runpy.run_path(str(ROOT / "Machine Learning" / "NLP" / "App" / "app_02.py"), run_name="__main__")
