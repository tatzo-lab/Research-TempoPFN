"""Project package.

The official TempoPFN checkout also uses the top-level package name ``src`` and
imports itself absolutely (``from src.data.containers import ...``). Rather than
shadowing one with the other, the upstream directory is appended to this
package's search path, so ``src.models`` and ``src.data`` come from upstream while
``src.model``, ``src.dataset``, ``src.schemas``, ``src.evaluation``, ``src.reporting``
and ``src.api`` come from this repository. The two sets of names do not overlap.
"""
from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_UPSTREAM = Path(__file__).resolve().parents[1] / "upstream" / "TempoPFN"
_UPSTREAM_SRC = Path(os.environ.get("TEMPOPFN_DIR", str(_DEFAULT_UPSTREAM))) / "src"

if _UPSTREAM_SRC.is_dir():
    _resolved = str(_UPSTREAM_SRC.resolve())
    if _resolved not in __path__:
        __path__.append(_resolved)
