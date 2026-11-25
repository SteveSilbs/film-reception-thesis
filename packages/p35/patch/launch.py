"""Explicitly load the stopword monkeypatch and execute a thesis Python script.

Works even on hosts with a preloaded third-party sitecustomize module.
"""
import importlib.util
from pathlib import Path
import runpy
import sys

patch_path = Path(__file__).with_name('sitecustomize.py')
spec = importlib.util.spec_from_file_location('dmc_stopword_instrumentation', patch_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
script_path = Path(sys.argv[1]).resolve()
sys.argv = [str(script_path)] + sys.argv[2:]
sys.path.insert(0, str(script_path.parent))
runpy.run_path(str(script_path), run_name='__main__')
