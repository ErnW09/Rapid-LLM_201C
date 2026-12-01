"""Project 1 (AFD), the hardware study: each what-if hardware file differs from its source only where it says.

The shared hardware configs are never edited (PROJECTS.md). What-ifs are new files in
configs/hardware-config/afd_whatif/, and this test is what lets a reader trust them.
"""

from pathlib import Path

import pytest
import yaml

import config

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "configs" / "hardware-config" / "course_project"
WHATIF = ROOT / "configs" / "hardware-config" / "afd_whatif"

# file -> (source, {dotted path: new value})
DECLARED = {
    "a100_80GB_1gpu_2x_capacity.yaml": ("a100_80GB_1gpu.yaml", {"tech_param.DRAM.size": "160 GB"}),
    "a100_80GB_1gpu_3x_bandwidth.yaml": ("a100_80GB_1gpu.yaml", {"tech_param.DRAM.bandwidth": "5958 GB"}),
}


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def test_every_whatif_file_is_declared():
    assert sorted(p.name for p in WHATIF.glob("*.yaml")) == sorted(DECLARED)


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_whatif_differs_only_in_declared_fields(name):
    source, changes = DECLARED[name]
    a = _flatten(yaml.safe_load((SRC / source).read_text()))
    b = _flatten(yaml.safe_load((WHATIF / name).read_text()))
    assert set(a) == set(b)
    diff = {k: b[k] for k in a if a[k] != b[k]}
    assert diff == changes


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_whatif_parses(name):
    config.parse_config(str(WHATIF / name), config_type="hardware")
