from pathlib import Path
import runpy
from modeling import run_experiment

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    run_experiment(root)
    runpy.run_path(str(root/'check_fixed_2026.py'),run_name='__main__')
