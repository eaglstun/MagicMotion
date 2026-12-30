"""Shared render settings for the CSV runner, Mac launcher and editor."""

import os
from dataclasses import dataclass, replace
from typing import Literal

import torch
from pipelines.denoising_cache import cache_from_env, cache_suffix


@dataclass(frozen=True)
class RenderSettings:
    steps: int = 50
    windowed: bool = False
    cache: bool | Literal["adaptive"] = False
    cfg_cutoff: bool = False
    int8: bool = False

    def suffix(self, preset=None):
        if preset:
            return f"_{preset}"
        return (
            ("_windowed" if self.windowed else "")
            + cache_suffix(self.cache)
            + ("_cfg_cutoff" if self.cfg_cutoff else "")
            + ("_int8" if self.int8 else "")
        )


PRESETS = {
    "preview": RenderSettings(10, windowed=True, cache="adaptive", cfg_cutoff=True),
    "balanced": RenderSettings(20, cache="adaptive", cfg_cutoff=True),
    "quality": RenderSettings(),
}


def preset_name(args):
    name = getattr(args, "preset", None) or os.environ.get("MAGICMOTION_PRESET")
    if not name:
        return None
    name = name.lower()
    if name not in PRESETS:
        raise ValueError(
            f"Unknown render preset {name!r}. Choose {', '.join(PRESETS)}."
        )
    return name


def supports_windows(device):
    return (
        device.type == "mps"
        and os.environ.get("MAGICMOTION_MPS_ATTENTION") != "0"
        and hasattr(torch.mps, "compile_shader")
    )


def render_settings(preset, device, *, dynamic_cfg=False, guidance_scale=6):
    # Named presets fully replace manual quality settings. A stale preview
    # environment must never silently enable approximations in Quality.
    if preset:
        settings = PRESETS[preset]
    else:
        settings = RenderSettings(
            steps=int(os.environ.get("MAGICMOTION_STEPS", "50")),
            windowed=os.environ.get("MAGICMOTION_MPS_ATTENTION") == "windowed",
            cache=cache_from_env(),
            cfg_cutoff=os.environ.get("MAGICMOTION_CFG_CUTOFF") == "1",
            int8=os.environ.get("MAGICMOTION_MPS_INT8") == "1",
        )
    if settings.steps < 1:
        raise ValueError("Denoising steps must be positive")
    return replace(
        settings,
        windowed=settings.windowed and supports_windows(device),
        cache=False if dynamic_cfg else settings.cache,
        cfg_cutoff=settings.cfg_cutoff and not dynamic_cfg and guidance_scale > 1,
        int8=settings.int8 and device.type == "mps",
    )
