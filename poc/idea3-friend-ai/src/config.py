"""Model presets and default configuration for Idea 3 PoC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


POC_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = POC_ROOT / "data" / "friend_memory.db"
RESULTS_DIR = POC_ROOT / "results"


@dataclass(frozen=True)
class ModelPreset:
    key: str
    hf_id: str
    description: str
    disable_thinking: bool = False
    default_temperature: float = 0.85
    default_top_p: float = 0.92


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen3-4b": ModelPreset(
        key="qwen3-4b",
        hf_id="Qwen/Qwen3-4B",
        description="Qwen3 4B (default baseline, bf16 ~8GB VRAM, no HF auth required)",
        disable_thinking=True,
    ),
    "qwen3-1.7b": ModelPreset(
        key="qwen3-1.7b",
        hf_id="Qwen/Qwen3-1.7B",
        description="Qwen3 1.7B (ultra-lightweight edge size, bf16 ~3.4GB VRAM)",
        disable_thinking=True,
    ),
    "gemma3-4b": ModelPreset(
        key="gemma3-4b",
        hf_id="google/gemma-3-4b-it",
        description="Gemma 3 4B IT (natural Japanese tone, requires HF token & license)",
        disable_thinking=False,
    ),
}

DEFAULT_MODEL_KEY = "qwen3-4b"


def resolve_model_id(model_name_or_key: str) -> tuple[str, bool]:
    """Resolve preset key or raw HF model ID to (hf_id, disable_thinking)."""
    key = model_name_or_key.strip().lower()
    if key in MODEL_PRESETS:
        preset = MODEL_PRESETS[key]
        return preset.hf_id, preset.disable_thinking
    # Auto-detect Qwen3 raw Hugging Face repo IDs
    disable_thinking = "qwen3" in key
    return model_name_or_key.strip(), disable_thinking
