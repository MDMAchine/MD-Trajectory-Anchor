<p align="center">
  <img src="assets/md_trajectory_anchor_header_animated.svg" alt="MD Trajectory Anchor V4 - Stateful Latent Path Stabilizer" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/verification-pytest%20%2B%20C%2B%2B20%20verified-00b8f0?style=flat-square" alt="pytest + C++20 verified" />
  <img src="https://img.shields.io/badge/runtimes-Lua%20%7C%20C%2B%2B20%20%7C%20Python%20%2B%20ComfyUI-4b8fe8?style=flat-square" alt="3 Runtimes" />
  <img src="https://img.shields.io/badge/license-GPL--3.0--or--later-253545?style=flat-square" alt="GPL-3.0-or-later" />
</p>

# MD Trajectory Anchor V4

Stateful latent path stabilizer for flow-matching and diffusion ODE/SDE trajectories. Implements a `step()` solver contract so external guiders (APG, ADG, PMG, CFG) remain fully active while per-step stabilization prevents latent drift, tonal shift, and mid-schedule oscillation.

## Architecture Summary

Each `step(xt, vt, t_curr, t_prev)` advances the latent through a deterministic, zero-bleed pipeline (state resets automatically on `step_index == 0` or latent size change):

1. **Entropy Measurement**: Computes Shannon entropy `H` from `xt` to modulate inertia and optional pressure.
2. **Euler Advance**: `out = xt + (t_prev - t_curr) * vt`, saving raw Euler output for NaN/Inf rollback.
3. **Latent Pressure (optional)**: Nudges RMS toward `pressure_target_rms` weighted by entropy proximity (hard-capped at `+-0.05%` per step).
4. **Memory Buffer (optional)**: 3-step ring buffer mean blend after warmup.
5. **Inertia Engine**: Two-buffer EMA velocity carry-over (`0.8 * vel_old + 0.2 * vel_raw`), entropy-modulated.
6. **Concept Lock**: Sigma-adaptive sigmoid stability mask pulling settled elements toward their previous state.
7. **Identity Anchor (optional)**: Captures a mid-sigma latent snapshot at `anchor_sigma` and applies a gentle pull-back.
8. **Tonal Anchor**: Captures spectral centroid and 4-band energy ratios at `anchor_sigma` and applies sigma-adaptive centroid tilt and band ratio corrections (hard-capped at `+-0.1%` per element).
9. **Look-Back Smoother (optional)**: SNR-adaptive EMA (`lb_lambda * sigma_ratio^lb_snr_power`).
10. **RMS Servo (optional)**: Downward-only descending RMS ceiling (`min + sigma_ratio^0.6 * (max - min)`).
11. **Safety Clamp + NaN Guard**: Rolls back to raw Euler on any NaN/Inf, then clamps to `[-safety_clamp, safety_clamp]`.

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `warmup_steps` | `int` | `2` | Steps to skip stateful corrections at generation start |
| `inertia_engine` | `bool` | `true` | Enable EMA velocity carry-over |
| `inertia_alpha` | `float` | `0.15` | Base inertia coefficient (entropy-modulated) |
| `memory_buffer` | `bool` | `false` | Enable 3-step ring buffer smoothing |
| `memory_blend` | `float` | `0.12` | Ring buffer blend weight |
| `concept_lock` | `bool` | `true` | Enable sigma-adaptive stability mask |
| `concept_sigma_power` | `float` | `1.0` | Sigma falloff exponent for concept lock |
| `identity_anchor` | `bool` | `false` | Capture and pull toward mid-sigma latent snapshot |
| `anchor_sigma` | `float` | `0.5` | `sigma_ratio` threshold for anchor capture |
| `anchor_blend` | `float` | `0.08` | Pull strength toward identity anchor |
| `tonal_anchor` | `bool` | `true` | Enable spectral centroid + 4-band ratio anchor |
| `tonal_strength` | `float` | `0.15` | Tonal correction scale (hard-capped at 0.1% per element) |
| `look_back_enabled` | `bool` | `false` | Enable SNR-adaptive look-back EMA smoother |
| `look_back_lambda` | `float` | `0.15` | Max look-back weight at high sigma |
| `look_back_snr_power` | `float` | `1.3` | Look-back sigma falloff exponent |
| `rms_servo` | `bool` | `false` | Enable downward-only descending RMS ceiling |
| `rms_target_min` | `float` | `1.2` | RMS ceiling at low sigma |
| `rms_target_max` | `float` | `2.5` | RMS ceiling at high sigma |
| `rms_servo_gain` | `float` | `0.6` | RMS servo correction gain |
| `latent_pressure` | `bool` | `false` | Enable entropy x RMS pressure correction |
| `pressure_target_rms` | `float` | `2.0` | Target RMS for latent pressure |
| `pressure_target_entropy` | `float` | `7.5` | Target Shannon entropy for latent pressure |
| `safety_clamp` | `float` | `2.5` | Max absolute latent magnitude after all corrections |

## 3-Runtime Support

| Runtime | Entry Point | Notes |
| --- | --- | --- |
| **HOT-Step-CPP (Lua)** | `hotstep/md_trajectory_anchor_V4.lua` + `hotstep/md_solver_commons.lua` | Canonical zero-allocation Lua solver for HOT-Step-CPP |
| **C++20 (Header-Only)** | `core/md_trajectory_anchor_core.hpp` | `md::trajectory_anchor::Solver` using `std::span<float>` |
| **Python / ComfyUI** | `core/md_trajectory_anchor_core.py` + `comfyui/MD_Trajectory_Anchor.py` | Pure-Python core + `MDTrajectoryAnchorSampler` ComfyUI node |

See [docs/MD_Trajectory_Anchor_V5_User_Manual.md](docs/MD_Trajectory_Anchor_V5_User_Manual.md) for extended workflow guidance.

## Verification

Run the local verification suite:

```bash
pytest -v
```

---

## More from MDMAchine Audio

Built by **MDMAchine Audio** ([mdmachine.audio](https://mdmachine.audio)):

- **BOUNCE** - Precision dynamics and transient shaping
- **BALANCE** - Spectral and tonal balance engineering
- **hs-link** - Low-latency HOT-Step integration bridge
- **STORM-Sampler** - Adaptive stiffness-switching ODE sampler for flow-matching models
