"""Launch serve.server with the embedded Python, whose sys.path is fixed by python313._pth.

The bundled dependencies live in libs/ next to this file, so both libs/ and the
package root (where serve/ lives) are prepended to sys.path before running the
server module as __main__.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "libs"))
sys.path.insert(0, str(ROOT))

runpy.run_module("serve.server", run_name="__main__")
