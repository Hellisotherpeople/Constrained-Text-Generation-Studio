"""Package entry point for Constrained Text Generation Studio (CTGS)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT_PATH = Path(__file__).resolve().with_name("Constrained-Text-Generation-Studio.py")
_CACHED_MODULE: ModuleType | None = None


def load_studio_module() -> ModuleType:
    """Import and return the main studio module."""
    global _CACHED_MODULE
    if _CACHED_MODULE is None:
        spec = importlib.util.spec_from_file_location("_ctgs_studio", _SCRIPT_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load studio module from {_SCRIPT_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CACHED_MODULE = module
    return _CACHED_MODULE


def main(argv: list[str] | None = None) -> None:
    """Launch the Constrained Text Generation Studio GUI."""
    studio = load_studio_module()
    studio.main(argv)


if __name__ == "__main__":
    main()
