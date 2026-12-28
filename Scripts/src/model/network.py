"""Building the pretrained model: upstream import path, config, weights."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

HF_REPO_ID = "AutoML-org/TempoPFN"
HF_CHECKPOINT = "models/checkpoint_38M.pth"
SCRIPTS_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM = SCRIPTS_ROOT / "upstream" / "TempoPFN"


def upstream_dir() -> Path:
    """Where the official TempoPFN checkout lives."""
    return Path(os.environ.get("TEMPOPFN_DIR", str(DEFAULT_UPSTREAM))).resolve()


def ensure_upstream_on_path() -> Path:
    """Put the official repository on sys.path and install the CPU fallbacks."""
    root = upstream_dir()
    if not (root / "src" / "models" / "model.py").exists():
        raise FileNotFoundError(
            f"TempoPFN checkout not found at {root}. "
            "Clone it there or set TEMPOPFN_DIR (see Scripts/README.md)."
        )
    from src.model.cpu_backend import install_cpu_fallbacks

    install_cpu_fallbacks()
    return root


def config_path() -> Path:
    return upstream_dir() / "configs" / "example.yaml"


def checkpoint_path() -> str:
    """Local path of the pretrained weights, downloading them on first use."""
    override = os.environ.get("TEMPOPFN_CHECKPOINT")
    if override:
        return override
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_CHECKPOINT)


@lru_cache(maxsize=1)
def build_model(num_threads: int = 2):
    """Load the pretrained model in eval mode on CPU. Cached: loading takes seconds."""
    import yaml

    ensure_upstream_on_path()
    torch.set_num_threads(num_threads)

    from src.models.model import TimeSeriesModel

    with open(config_path()) as handle:
        config = yaml.safe_load(handle)
    model = TimeSeriesModel(**config["TimeSeriesModel"])
    checkpoint = torch.load(checkpoint_path(), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def num_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())
