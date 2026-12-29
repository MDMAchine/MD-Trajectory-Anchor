# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""
ComfyUI custom sampler node wrapper for MD Trajectory Anchor V4.

Exposes a ComfyUI-compatible SAMPLER node backed by core.md_trajectory_anchor_core.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from core.md_trajectory_anchor_core import TrajectoryAnchorConfig, TrajectoryAnchorSolver


def _flatten_to_list(x: Any) -> Tuple[list, Any]:
    """Convert a torch.Tensor, numpy.ndarray, or list to a flat Python float list."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        arr = x.detach().cpu().reshape(-1).tolist()
        return [float(v) for v in arr], ("torch", x.shape, x.dtype, x.device)
    if hasattr(x, "reshape") and hasattr(x, "tolist"):
        arr = x.reshape(-1).tolist()
        return [float(v) for v in arr], ("numpy", x.shape, x.dtype)
    return [float(v) for v in x], ("list", len(x))


def _restore_from_list(flat: list, meta: Any) -> Any:
    """Restore flat float list back to original tensor/array/list container."""
    kind = meta[0]
    if kind == "torch":
        import torch  # type: ignore

        _, shape, dtype, device = meta
        return torch.tensor(flat, dtype=dtype, device=device).reshape(shape)
    if kind == "numpy":
        import numpy as np  # type: ignore

        _, shape, dtype = meta
        return np.asarray(flat, dtype=dtype).reshape(shape)
    return flat


class TrajectoryAnchorSamplerCallable:
    """Callable sampler object compatible with ComfyUI KSAMPLER / SamplerCustom."""

    def __init__(self, config: TrajectoryAnchorConfig) -> None:
        self.config = config

    def __call__(
        self,
        model: Callable[..., Any],
        x: Any,
        sigmas: Any,
        extra_args: Dict[str, Any] | None = None,
        callback: Callable[[Dict[str, Any]], None] | None = None,
        disable: bool | None = None,
    ) -> Any:
        extra_args = {} if extra_args is None else extra_args
        solver = TrajectoryAnchorSolver(self.config)
        sigma_list = [float(s) for s in sigmas]
        cur = x

        for i in range(len(sigma_list) - 1):
            t_curr = sigma_list[i]
            t_next = sigma_list[i + 1]
            denoised = model(cur, t_curr, **extra_args)

            # Convert denoised prediction to flow velocity: vt = (cur - denoised) / sigma
            flat_x, meta = _flatten_to_list(cur)
            flat_d, _ = _flatten_to_list(denoised)
            inv_sigma = 1.0 / max(t_curr, 1e-8)
            flat_v = [(flat_x[k] - flat_d[k]) * inv_sigma for k in range(len(flat_x))]

            flat_next = solver.step(flat_x, flat_v, t_curr, t_next, step_index=i)
            cur = _restore_from_list(flat_next, meta)

            if callback is not None:
                callback({"x": cur, "i": i, "sigma": t_curr, "denoised": denoised})

        return cur


class MDTrajectoryAnchorSampler:
    """ComfyUI node: MD Trajectory Anchor V4 Sampler."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "warmup_steps": ("INT", {"default": 2, "min": 0, "max": 10, "step": 1}),
                "inertia_engine": ("BOOLEAN", {"default": True}),
                "inertia_alpha": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "concept_lock": ("BOOLEAN", {"default": True}),
                "concept_sigma_power": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.1}),
                "tonal_anchor": ("BOOLEAN", {"default": True}),
                "tonal_strength": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "safety_clamp": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 5.0, "step": 0.1}),
            },
            "optional": {
                "memory_buffer": ("BOOLEAN", {"default": False}),
                "memory_blend": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.5, "step": 0.01}),
                "identity_anchor": ("BOOLEAN", {"default": False}),
                "anchor_sigma": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
                "anchor_blend": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
                "look_back_enabled": ("BOOLEAN", {"default": False}),
                "look_back_lambda": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.5, "step": 0.01}),
                "look_back_snr_power": ("FLOAT", {"default": 1.3, "min": 0.2, "max": 3.0, "step": 0.1}),
                "rms_servo": ("BOOLEAN", {"default": False}),
                "rms_target_min": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 3.0, "step": 0.1}),
                "rms_target_max": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 5.0, "step": 0.1}),
                "rms_servo_gain": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.05}),
                "latent_pressure": ("BOOLEAN", {"default": False}),
                "pressure_target_rms": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 4.0, "step": 0.1}),
                "pressure_target_entropy": ("FLOAT", {"default": 7.5, "min": 2.0, "max": 12.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/custom_sampling/samplers"

    def get_sampler(
        self,
        warmup_steps: int = 2,
        inertia_engine: bool = True,
        inertia_alpha: float = 0.15,
        concept_lock: bool = True,
        concept_sigma_power: float = 1.0,
        tonal_anchor: bool = True,
        tonal_strength: float = 0.15,
        safety_clamp: float = 2.5,
        memory_buffer: bool = False,
        memory_blend: float = 0.12,
        identity_anchor: bool = False,
        anchor_sigma: float = 0.5,
        anchor_blend: float = 0.08,
        look_back_enabled: bool = False,
        look_back_lambda: float = 0.15,
        look_back_snr_power: float = 1.3,
        rms_servo: bool = False,
        rms_target_min: float = 1.2,
        rms_target_max: float = 2.5,
        rms_servo_gain: float = 0.6,
        latent_pressure: bool = False,
        pressure_target_rms: float = 2.0,
        pressure_target_entropy: float = 7.5,
    ) -> Tuple[Any]:
        cfg = TrajectoryAnchorConfig(
            warmup_steps=warmup_steps,
            inertia_engine=inertia_engine,
            inertia_alpha=inertia_alpha,
            memory_buffer=memory_buffer,
            memory_blend=memory_blend,
            concept_lock=concept_lock,
            concept_sigma_power=concept_sigma_power,
            identity_anchor=identity_anchor,
            anchor_sigma=anchor_sigma,
            anchor_blend=anchor_blend,
            tonal_anchor=tonal_anchor,
            tonal_strength=tonal_strength,
            look_back_enabled=look_back_enabled,
            look_back_lambda=look_back_lambda,
            look_back_snr_power=look_back_snr_power,
            rms_servo=rms_servo,
            rms_target_min=rms_target_min,
            rms_target_max=rms_target_max,
            rms_servo_gain=rms_servo_gain,
            latent_pressure=latent_pressure,
            pressure_target_rms=pressure_target_rms,
            pressure_target_entropy=pressure_target_entropy,
            safety_clamp=safety_clamp,
        )
        sampler_fn = TrajectoryAnchorSamplerCallable(cfg)
        try:
            from comfy.samplers import KSAMPLER  # type: ignore

            return (KSAMPLER(sampler_fn),)
        except ImportError:
            return (sampler_fn,)


NODE_CLASS_MAPPINGS = {
    "MDTrajectoryAnchorSampler": MDTrajectoryAnchorSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MDTrajectoryAnchorSampler": "MD Trajectory Anchor V4 (Sampler)",
}
