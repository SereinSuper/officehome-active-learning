"""Run the separately registered reliability study without changing stages 01-05."""
import runpy
from pathlib import Path
import sys

source = Path(__file__).resolve().parents[1] / 'experiments/06_reliable_active_learning/src'
sys.path.insert(0, str(source))
runpy.run_path(str(source / 'study.py'), run_name='__main__')
