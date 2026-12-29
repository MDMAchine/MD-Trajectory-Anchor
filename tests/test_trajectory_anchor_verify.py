# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
"""Mechanical verification suite for MD Trajectory Anchor V4."""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import pytest

from comfyui.MD_Trajectory_Anchor import (
    MDTrajectoryAnchorSampler,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from core.md_trajectory_anchor_core import (
    TrajectoryAnchorConfig,
    TrajectoryAnchorSolver,
    compute_band_energy,
    compute_rms,
    compute_shannon_entropy,
    compute_spectral_centroid,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_python_core_math_and_state_reset() -> None:
    cfg = TrajectoryAnchorConfig(
        warmup_steps=1,
        inertia_engine=True,
        memory_buffer=True,
        concept_lock=True,
        identity_anchor=True,
        anchor_sigma=0.6,
        tonal_anchor=True,
        look_back_enabled=True,
        rms_servo=True,
        latent_pressure=True,
        safety_clamp=2.5,
    )
    solver = TrajectoryAnchorSolver(cfg)

    n = 32
    xt = [math.sin(i * 0.3) * 1.2 for i in range(n)]
    vt = [math.cos(i * 0.2) * 0.4 for i in range(n)]
    sigmas = [1.0, 0.8, 0.55, 0.3, 0.1, 0.0]

    cur = list(xt)
    for idx in range(len(sigmas) - 1):
        cur = solver.step(cur, vt, sigmas[idx], sigmas[idx + 1], step_index=idx)
        assert len(cur) == n
        assert all(math.isfinite(v) for v in cur)
        assert all(abs(v) <= cfg.safety_clamp + 1e-9 for v in cur)

    # Verify clean state reset on step_index == 0 (no bleed between generations)
    run_a = solver.step(xt, vt, 1.0, 0.8, step_index=0)
    run_b = solver.step(xt, vt, 1.0, 0.8, step_index=0)
    assert run_a == run_b

    # Verify NaN rollback + safety clamp
    vt_nan = [float("nan")] * n
    out_safe = solver.step(xt, vt_nan, 0.8, 0.6, step_index=1)
    assert all(abs(v) <= cfg.safety_clamp + 1e-9 for v in out_safe)


def test_python_core_helper_metrics() -> None:
    vec = [1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.5, -0.5]
    assert compute_rms(vec) > 0.0
    assert compute_shannon_entropy(vec) > 0.0
    assert 0.0 <= compute_spectral_centroid(vec) <= len(vec) - 1
    bands = compute_band_energy(vec)
    assert len(bands) == 4
    assert all(b >= 0.0 for b in bands)


def test_comfyui_node_contract_and_synthetic_step() -> None:
    assert "MDTrajectoryAnchorSampler" in NODE_CLASS_MAPPINGS
    assert "MDTrajectoryAnchorSampler" in NODE_DISPLAY_NAME_MAPPINGS

    node_cls = NODE_CLASS_MAPPINGS["MDTrajectoryAnchorSampler"]
    assert node_cls is MDTrajectoryAnchorSampler

    input_types = node_cls.INPUT_TYPES()
    assert "required" in input_types
    assert "warmup_steps" in input_types["required"]
    assert "safety_clamp" in input_types["required"]
    assert node_cls.RETURN_TYPES == ("SAMPLER",)
    assert node_cls.FUNCTION == "get_sampler"

    node = node_cls()
    (sampler,) = node.get_sampler()
    # Unwrap KSAMPLER if comfy is installed, otherwise callable directly
    sampler_fn = getattr(sampler, "sampler_function", sampler)

    def dummy_model(x, sigma, **kwargs):
        return [v * 0.85 for v in x]

    x0 = [0.4, -0.6, 0.8, -0.2, 0.1, -0.9, 0.3, -0.5]
    sigmas = [1.0, 0.6, 0.3, 0.0]
    out = sampler_fn(dummy_model, x0, sigmas)
    assert len(out) == len(x0)
    assert all(math.isfinite(v) for v in out)


def test_cpp20_header_compile_check() -> None:
    hpp = REPO_ROOT / "core" / "md_trajectory_anchor_core.hpp"
    assert hpp.is_file()
    src = hpp.read_text(encoding="utf-8")
    assert "#pragma once" in src
    assert "namespace md::trajectory_anchor" in src
    assert "std::span<float>" in src

    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
    if compiler is None:
        # Structural sanity check when no C++ compiler is on PATH
        assert src.count("{") == src.count("}")
        return

    harness = (
        f'#include "{hpp.as_posix()}"\n'
        "#include <vector>\n"
        "int main() {\n"
        "  md::trajectory_anchor::Solver s;\n"
        "  std::vector<float> xt(16, 0.5f), vt(16, 0.1f);\n"
        "  s.step(xt, vt, 1.0, 0.8, 0);\n"
        "  s.step(xt, vt, 0.8, 0.5, 1);\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        cpp_file = pathlib.Path(td) / "check.cpp"
        out_bin = pathlib.Path(td) / "check.exe"
        cpp_file.write_text(harness, encoding="utf-8")
        if pathlib.Path(compiler).stem.lower() == "cl":
            cmd = [compiler, "/std:c++20", "/EHsc", str(cpp_file), f"/Fe:{out_bin}"]
        else:
            cmd = [compiler, "-std=c++20", "-Wall", "-Wextra", str(cpp_file), "-o", str(out_bin)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"C++20 compile failed:\n{res.stdout}\n{res.stderr}"


def test_svg_header_and_readme_hygiene() -> None:
    svg_path = REPO_ROOT / "assets" / "md_trajectory_anchor_header_animated.svg"
    readme_path = REPO_ROOT / "README.md"

    svg_text = svg_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # Valid XML, viewBox, SMIL animations, zero JS, zero em dashes
    root = ET.fromstring(svg_text)
    assert root.attrib.get("viewBox") == "0 0 690 350"
    assert "<script" not in svg_text.lower()
    assert "<animate" in svg_text
    assert "\u2014" not in svg_text and "&#x2014;" not in svg_text
    assert "\u2014" not in readme_text and "&#x2014;" not in readme_text
    assert "assets/md_trajectory_anchor_header_animated.svg" in readme_text
    assert "https://mdmachine.audio" in readme_text


def test_zero_ip_leaks_in_canonical_files() -> None:
    # Build drive-letter pattern dynamically without literal archive drive paths
    drive_pat = "[" + chr(67) + chr(68) + r"]:\\"
    leak_re = re.compile(r"PingPong|INTERNAL|Standing Wave|" + drive_pat, re.IGNORECASE)

    scan_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "__init__.py",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".gitignore",
        *(REPO_ROOT / "hotstep").glob("*.lua"),
        *(REPO_ROOT / "core").glob("*"),
        *(REPO_ROOT / "comfyui").glob("*.py"),
        *(REPO_ROOT / "docs").glob("*.md"),
        *(REPO_ROOT / "assets").glob("*.svg"),
    ]

    hits = []
    for p in scan_paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")

    assert not hits, "IP leak(s) detected:\n" + "\n".join(hits)
