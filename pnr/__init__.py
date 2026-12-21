"""pnr - offline auto place-and-route engine and agent tools for KiCad boards (see pnr/README.md).

The modules import each other as top-level names (`import router`), so this package puts its own folder on sys.path.
Command line: `python -m pnr --help`.
"""
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)
