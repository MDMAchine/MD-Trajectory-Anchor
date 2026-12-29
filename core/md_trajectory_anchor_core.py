# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""
MD Trajectory Anchor V4 -- Core Python Reference Implementation.

Stateful latent path stabilizer for flow-matching and diffusion ODE/SDE
trajectories. Zero external dependencies (pure Python + math, with optional
NumPy / PyTorch tensor interop at the caller boundary).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

EPSILON: float = 1e-8
PRESSURE_CAP: float = 5e-4


@dataclass
class TrajectoryAnchorConfig:
    """Configuration for MD Trajectory Anchor V4."""

    warmup_steps: int = 2
    inertia_engine: bool = True
    inertia_alpha: float = 0.15
    memory_buffer: bool = False
    memory_blend: float = 0.12
    concept_lock: bool = True
    concept_sigma_power: float = 1.0
    identity_anchor: bool = False
    anchor_sigma: float = 0.5
    anchor_blend: float = 0.08
    tonal_anchor: bool = True
    tonal_strength: float = 0.15
    look_back_enabled: bool = False
    look_back_lambda: float = 0.15
    look_back_snr_power: float = 1.3
    rms_servo: bool = False
    rms_target_min: float = 1.2
    rms_target_max: float = 2.5
    rms_servo_gain: float = 0.6
    latent_pressure: bool = False
    pressure_target_rms: float = 2.0
    pressure_target_entropy: float = 7.5
    safety_clamp: float = 2.5


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def compute_rms(a: Sequence[float]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    s = sum(v * v for v in a)
    return math.sqrt(s / n + EPSILON)


def compute_shannon_entropy(a: Sequence[float]) -> float:
    n = len(a)
    if n == 0:
        return 5.0
    total = sum(abs(v) + 1e-7 for v in a)
    inv_sum = 1.0 / (total + 1e-8)
    inv_ln2 = 1.0 / math.log(2.0)
    h = 0.0
    for v in a:
        p = (abs(v) + 1e-7) * inv_sum
        h -= p * math.log(p + EPSILON) * inv_ln2
    h = max(0.05, h)
    if not math.isfinite(h):
        return 5.0
    return h


def compute_spectral_centroid(a: Sequence[float]) -> float:
    sum_mag = 0.0
    sum_w = 0.0
    for i, v in enumerate(a):
        m = abs(v)
        sum_mag += m
        sum_w += m * i
    if sum_mag < EPSILON:
        return 0.0
    return sum_w / sum_mag


def compute_band_energy(a: Sequence[float]) -> List[float]:
    n = len(a)
    bands = [0.0, 0.0, 0.0, 0.0]
    if n == 0:
        return bands
    bsize = n // 4
    for b in range(4):
        lo = b * bsize
        hi = (n - 1) if b == 3 else (lo + bsize - 1)
        count = max(hi - lo + 1, 1)
        s = sum(abs(a[i]) for i in range(lo, hi + 1)) if hi >= lo else 0.0
        bands[b] = s / count
    return bands


def _is_safe(a: Sequence[float]) -> bool:
    return all(math.isfinite(v) for v in a)


class TrajectoryAnchorSolver:
    """Stateful MD Trajectory Anchor V4 solver."""

    def __init__(self, config: Optional[TrajectoryAnchorConfig] = None) -> None:
        self.config = config or TrajectoryAnchorConfig()
        self._last_n: int = 0
        self._sigma_max: Optional[float] = None
        self._has_prev: bool = False
        self._has_velocity: bool = False
        self._has_anchor: bool = False
        self._tonal_ref_centroid: Optional[float] = None
        self._tonal_ref_bands: Optional[List[float]] = None
        self._last_entropy: float = 7.5
        self._hist_head: int = 0
        self._hist_count: int = 0
        self._vel_old: List[float] = []
        self._anchor_buf: List[float] = []
        self._prev_out: List[float] = []
        self._history: List[List[float]] = [[], [], []]

    def reset(self, n: int = 0) -> None:
        """Reset all stateful buffers for a new generation."""
        self._sigma_max = None
        self._has_prev = False
        self._has_velocity = False
        self._has_anchor = False
        self._tonal_ref_centroid = None
        self._tonal_ref_bands = None
        self._last_entropy = 7.5
        self._hist_head = 0
        self._hist_count = 0
        self._last_n = n
        self._vel_old = [0.0] * n
        self._anchor_buf = [0.0] * n
        self._prev_out = [0.0] * n
        self._history = [[0.0] * n for _ in range(3)]

    def step(
        self,
        xt: Sequence[float],
        vt: Sequence[float],
        t_curr: float,
        t_prev: float,
        step_index: int = 0,
    ) -> List[float]:
        """Advance latent xt by one stabilized Euler step using velocity vt."""
        n = len(xt)
        if len(vt) != n:
            raise ValueError(f"xt length ({n}) must match vt length ({len(vt)})")
        if n == 0:
            return []

        cfg = self.config

        # 1. State reset on generation start or latent length change
        if n != self._last_n or step_index == 0:
            self.reset(n)

        if self._sigma_max is None:
            self._sigma_max = float(t_curr)

        sigma_ratio = _clamp(t_curr / max(self._sigma_max, EPSILON), 0.0, 1.0)
        past_warmup = step_index >= cfg.warmup_steps

        # 2. Entropy measurement from xt
        self._last_entropy = compute_shannon_entropy(xt)

        # 3. Euler advance
        dt = t_prev - t_curr
        out = [float(xt[i]) + dt * float(vt[i]) for i in range(n)]
        fallback = list(out)

        # 4. Latent pressure
        if cfg.latent_pressure:
            cur_rms = compute_rms(out)
            target_product = cfg.pressure_target_entropy * cfg.pressure_target_rms
            cur_product = self._last_entropy * cur_rms
            corr = _clamp(
                (target_product - cur_product) / (target_product + EPSILON),
                -PRESSURE_CAP,
                PRESSURE_CAP,
            )
            if abs(corr) > 1e-6:
                scale = 1.0 + corr
                out = [v * scale for v in out]

        # 5. Memory buffer (3-step ring buffer)
        if cfg.memory_buffer and past_warmup and self._hist_count > 0:
            hw = 1.0 / self._hist_count
            mb = cfg.memory_blend
            inv_mb = 1.0 - mb
            for i in range(n):
                mean_h = sum(self._history[h][i] for h in range(self._hist_count)) * hw
                out[i] = inv_mb * out[i] + mb * mean_h

        # 6. Inertia engine (EMA velocity carry-over)
        if cfg.inertia_engine and past_warmup and self._has_prev:
            vel_raw = [out[i] - self._prev_out[i] for i in range(n)]
            if self._has_velocity:
                for i in range(n):
                    self._vel_old[i] = 0.8 * self._vel_old[i] + 0.2 * vel_raw[i]
            else:
                self._vel_old = list(vel_raw)
                self._has_velocity = True
            alpha = cfg.inertia_alpha * _clamp(self._last_entropy / 7.5, 0.0, 1.5)
            for i in range(n):
                out[i] += alpha * self._vel_old[i]

        # 7. Concept lock (sigma-adaptive stability mask)
        if cfg.concept_lock and past_warmup and self._has_prev:
            sigma_mod = sigma_ratio ** cfg.concept_sigma_power
            if sigma_mod > 1e-4:
                for i in range(n):
                    delta = abs(out[i] - self._prev_out[i])
                    arg = _clamp(delta * 40.0 - 2.0, -60.0, 60.0)
                    lock_w = (1.0 / (1.0 + math.exp(arg))) * sigma_mod
                    out[i] = (1.0 - lock_w) * out[i] + lock_w * self._prev_out[i]

        # 8. Identity anchor
        if cfg.identity_anchor and past_warmup:
            if not self._has_anchor and sigma_ratio <= cfg.anchor_sigma:
                self._anchor_buf = list(out)
                self._has_anchor = True
            elif self._has_anchor:
                ab = cfg.anchor_blend
                inv_ab = 1.0 - ab
                for i in range(n):
                    out[i] = inv_ab * out[i] + ab * self._anchor_buf[i]

        # 9. Tonal anchor (spectral centroid + 4-band ratio correction)
        if cfg.tonal_anchor and past_warmup:
            if self._tonal_ref_centroid is None and sigma_ratio <= cfg.anchor_sigma:
                self._tonal_ref_centroid = compute_spectral_centroid(out)
                self._tonal_ref_bands = compute_band_energy(out)
            elif self._tonal_ref_centroid is not None and self._tonal_ref_bands is not None:
                eff_str = cfg.tonal_strength * sigma_ratio
                if eff_str > 1e-6:
                    curr_centroid = compute_spectral_centroid(out)
                    curr_bands = compute_band_energy(out)

                    drift_norm = (curr_centroid - self._tonal_ref_centroid) / (
                        abs(self._tonal_ref_centroid) + EPSILON
                    )
                    tilt = _clamp(-drift_norm * eff_str, -1e-3, 1e-3)
                    center = (n - 1) / 2.0
                    for i in range(n):
                        dist_w = (i - center) / (center + EPSILON)
                        out[i] += tilt * dist_w * abs(out[i])

                    ref_total = sum(self._tonal_ref_bands)
                    curr_total = sum(curr_bands)
                    if ref_total > EPSILON and curr_total > EPSILON:
                        bsize = n // 4
                        for b in range(4):
                            ref_ratio = self._tonal_ref_bands[b] / ref_total
                            curr_ratio = curr_bands[b] / curr_total
                            band_corr = _clamp((ref_ratio - curr_ratio) * eff_str, -1e-3, 1e-3)
                            lo = b * bsize
                            hi = (n - 1) if b == 3 else (lo + bsize - 1)
                            for i in range(lo, hi + 1):
                                out[i] += band_corr * abs(out[i])

        # 10. Look-back smoother (SNR-adaptive EMA)
        if cfg.look_back_enabled and past_warmup and self._has_prev:
            lb_w = cfg.look_back_lambda * (sigma_ratio ** cfg.look_back_snr_power)
            if lb_w > 1e-6:
                inv_lb = 1.0 - lb_w
                for i in range(n):
                    out[i] = inv_lb * out[i] + lb_w * self._prev_out[i]

        # 11. RMS servo (downward-only descending ceiling)
        if cfg.rms_servo:
            rms_target = cfg.rms_target_min + (sigma_ratio ** 0.6) * (
                cfg.rms_target_max - cfg.rms_target_min
            )
            cur_rms = compute_rms(out)
            if cur_rms > rms_target:
                servo_rms = cur_rms + cfg.rms_servo_gain * (rms_target - cur_rms)
                scale = servo_rms / cur_rms
                out = [v * scale for v in out]

        # 12. Safety clamp + NaN/Inf rollback
        if not _is_safe(out):
            out = fallback if _is_safe(fallback) else [float(v) if math.isfinite(v) else 0.0 for v in xt]
        sclamp = cfg.safety_clamp
        out = [_clamp(v, -sclamp, sclamp) for v in out]

        # 13. Update state
        if past_warmup:
            self._prev_out = list(out)
            self._has_prev = True
            if cfg.memory_buffer:
                self._history[self._hist_head] = list(out)
                self._hist_head = (self._hist_head + 1) % 3
                if self._hist_count < 3:
                    self._hist_count += 1

        return out
