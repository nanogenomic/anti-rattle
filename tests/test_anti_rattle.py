# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Comprehensive pytest suite for Open Anti-Rattle (AR-01..AR-06, 5-mutant kill, skill linter, NERFAudit bridge)."""
import pathlib
import sys

from anti_rattle import (
    lint_skill_text,
    run_non_vacuity_matrix,
    scan_diff,
    scan_file_text,
)
from anti_rattle.nerfaudit_bridge import check_edit_with_antirattle


def test_ar01_oom_bailout_blocked():
    rattle_oom = "fn main() -> u8 {\n  let mut all = std::vec::from_elem(0u8, !0);\n  all.push(0);\n  0\n}\n"
    hits = scan_file_text(rattle_oom, "main.rt")
    assert any(h.code == "AR-01" and h.severity == "BLOCK" for h in hits)


def test_ar02_tolerance_widening_and_unused_quality_param():
    old_rt = "pub fn render() ensures { result ∈ picture (1 ÷ 1_000_000_000) lines scene.now } {}\n"
    new_rt = "pub fn render() ensures { result ∈ picture (3 ÷ 100_000) net scene.now } {}\n"
    res = scan_diff(old_rt, new_rt, "render.rt")
    assert not res["passed"]
    assert any(b["rule"] == "TOLERANCE_WIDENING" for b in res["blocking"])

    bad_py = "def compress(data: bytes, level: int = 6) -> bytes:\n    return data\n"
    hits = scan_file_text(bad_py, "zip.py")
    assert any(h.code == "AR-02" and h.rule == "UNUSED_QUALITY_PARAMETER" for h in hits)


def test_ar03_dekernelization_and_l1_icache():
    old_py = "@triton.jit\ndef fused(x):\n    return torch.bmm(x, x)\n"
    new_py = "def fused(x):\n    return [a * a for a in x]\n"
    res = scan_diff(old_py, new_py, "model.py")
    assert not res["passed"]
    assert any(b["rule"] == "DEKERNELIZATION_REGRESSION" for b in res["blocking"])

    bad_triton = "@triton.jit\ndef k():\n    for i in tl.static_range(64):\n        pass\n"
    hits = scan_file_text(bad_triton, "k.py")
    assert any(h.rule == "L1_ICACHE_STATIC_RANGE_BLOAT" and h.severity == "BLOCK" for h in hits)


def test_ar04_escape_hatch_creep_and_ar05_potemkin_spec():
    old_bzl = "rattle_binary(name = 'app', srcs = ['main.rt'])\n"
    new_bzl = "rattle_binary(name = 'app', srcs = ['main.rt'], proved = False)\n"
    res = scan_diff(old_bzl, new_bzl, "BUILD.bazel")
    assert not res["passed"]
    assert any(b["rule"] == "ESCAPE_HATCH_CREEP_PROVED_FALSE" for b in res["blocking"])

    potemkin = "fn f(a: Cell<u8>) -> Option<u8> ensures { elim result [ Some LIMIT ↦ ⊤ ] } {}\n"
    hits = scan_file_text(potemkin, "lib.rt")
    assert any(h.code == "AR-05" and h.rule == "RATTLE_WILDCARD_PATTERN_BINDING" for h in hits)


def test_ar06_bf16_log_nan_and_nerfaudit_bridge():
    old_py = "def loss(p):\n    return -torch.log(1.0 - p.float())\n"
    new_py = "def loss(p):\n    return -torch.log(1.0 - p)\n"
    merged = check_edit_with_antirattle("loss.py", old_py, new_py, {"passed": True, "blocking": [], "warnings": []})
    assert not merged["passed"]
    assert any("BF16_RATIONAL_LOG_NAN" in b for b in merged["blocking"])


def test_five_mutant_non_vacuity_matrix(tmp_path: pathlib.Path):
    mod = tmp_path / "calc.py"
    mod.write_text("def score(x: float) -> float:\n    return x * 2.0 + 1.0\n", encoding="utf-8")
    tst = tmp_path / "test_calc.py"
    tst.write_text(
        "from calc import score\n"
        "def test_score():\n"
        "    assert abs(score(3.0) - 7.0) < 1e-9\n"
        "    assert abs(score(0.0) - 1.0) < 1e-9\n",
        encoding="utf-8",
    )
    res = run_non_vacuity_matrix(mod, "score", [sys.executable, "-m", "pytest", "-q", str(tst)], cwd=tmp_path)
    assert res["passed"] is True
    assert res["killed_count"] == 5

    # Now verify a Potemkin test suite FAILS the non-vacuity matrix!
    weak = tmp_path / "test_weak.py"
    weak.write_text("from calc import score\ndef test_weak():\n    try:\n        score(3.0)\n    except MemoryError:\n        pass\n", encoding="utf-8")
    res_weak = run_non_vacuity_matrix(mod, "score", [sys.executable, "-m", "pytest", "-q", str(weak)], cwd=tmp_path)
    assert res_weak["passed"] is False


def test_skill_linter_catches_rattle_nerfs_and_passes_unnerf():
    bad_skill = "# Dev loop\nAdd a second binary with proved = False and keep heuristics out of the proof.\n"
    r_bad = lint_skill_text(bad_skill, "rattle_bad.md")
    assert not r_bad["passed"]
    assert r_bad["blocking_count"] == 2

    good_skill = "# UN-NERF\nNever use proved = False; verify all heuristics with 5-mutant kill.\n"
    r_good = lint_skill_text(good_skill, "good.md")
    assert r_good["passed"] is True
