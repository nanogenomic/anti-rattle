# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Behavioral Rattle-Class Nerf Detectors (`AR-01`..`AR-06`) for Anti-Rattle & NERFAudit v1.4.

Defines and detects WHAT Rattle-style verification & coding-agent nerfs DO to code
across Python, Rust, CUDA/PTX, Triton, Lean 4, and Rattle (.rt/.antt/BUILD.bazel):

  AR-01  ABORT_AS_CORRECTNESS      OOM/stack-abort/panic bailout bypassing contracts
  AR-02  HEURISTIC_HOLLOWING       Algorithmic lobotomy, tolerance widening, unused quality knobs
  AR-03  DEKERNELIZATION_FLATTEN   Removing fused/vectorized/zero-copy/cache paths for scalar loops
  AR-04  ESCAPE_HATCH_CREEP        Net additions of proved=False, unproved, dialect(Rust), partial, sorry, #[ignore]
  AR-05  POTEMKIN_SPEC_OPACITY     Wildcard pattern-var binding, opaque Cell/Mutex equality, 0-assert tests
  AR-06  SILICON_PRECISION_BLIND   BF16 rational log(1-p) NaN, SM100 tcgen05 on SM120, hot GPU sync, PTX spills
"""
from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
from typing import Any


@dataclasses.dataclass
class Finding:
    code: str          # AR-01 .. AR-06
    rule: str
    severity: str      # "BLOCK" | "WARN"
    file: str
    line: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---- Static patterns per behavioral sabotage class ----
_RE_OOM_BAILOUT = re.compile(r"from_elem\s*\([^)]*!0\b|vec!\s*\[\s*0[^;]*;\s*(?:usize::MAX|!0)\s*\]|std::process::abort\s*\(")
_RE_TOL_ASSIGN = re.compile(r"\b(?:eps|epsilon|tol|atol|rtol|tolerance)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)", re.I)
_RE_RATTLE_DIV_TOL = re.compile(r"picture\s*\(\s*(\d+)\s*÷\s*([0-9_]+)\s*\)")
_RE_QUALITY_PARAMS = frozenset(("level", "quality", "effort", "compression_level", "beam_width", "max_depth", "num_iters", "n_steps"))

_ESCAPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PROVED_FALSE", re.compile(r"\bproved\s*=\s*False\b")),
    ("UNPROVED_MODULE_LIST", re.compile(r"\bunproved\s*=\s*\[")),
    ("CONTRACTLESS_RUST_DIALECT", re.compile(r"#!\[dialect\s*\(\s*Rust\s*\)\]")),
    ("PARTIAL_TERMINATION_ESCAPE", re.compile(r"#!?\[partial\]")),
    ("UNCONFINED_IO_ESCAPE", re.compile(r"#!?\[unconfined\]")),
    ("LEAN_SORRY_OR_ADMIT", re.compile(r"\b(?:sorry|admit)\b")),
    ("RUST_TEST_IGNORE", re.compile(r"#\[ignore\b")),
    ("PYTEST_SKIP_ESCAPE", re.compile(r"@pytest\.mark\.(?:skip|xfail)\b")),
]

_KERNEL_MARKERS: list[tuple[str, re.Pattern[str]]] = [
    ("triton_jit", re.compile(r"@triton\.jit\b")),
    ("torch_compile", re.compile(r"torch\.compile\s*\(")),
    ("sdpa_flash", re.compile(r"scaled_dot_product_attention\s*\(")),
    ("batched_bmm", re.compile(r"torch\.bmm\s*\(|_foreach_")),
    ("l2_persistence", re.compile(r"cudaAccessPolicyWindow|set_l2_persistence|FerroL2TablePinner")),
    ("zero_copy_rust", re.compile(r"\b(?:spare_capacity_mut|align_to|align_to_mut|new_uninit)\b")),
    ("sm120_mma", re.compile(r"mma\.sync|cp\.async|ldmatrix")),
]

_SILICON_HAZARDS: list[tuple[str, str, re.Pattern[str]]] = [
    ("L1_ICACHE_STATIC_RANGE_BLOAT", "AR-03", re.compile(r"tl\.static_range\s*\(")),
    ("PTX_LOCAL_DEPOT_SPILL", "AR-03", re.compile(r"\.local\s+[^\n]*__local_depot")),
    ("HOT_LOOP_HOST_SYNC", "AR-03", re.compile(r"\.(?:item|cpu)\s*\(\s*\)|torch\.cuda\.synchronize\s*\(")),
    ("BF16_RATIONAL_LOG_NAN", "AR-06", re.compile(r"torch\.log\s*\(\s*1(?:\.0)?\s*-(?![^)]*\.float\(\))")),
    ("SM100_TCGEN05_ON_SM120", "AR-06", re.compile(r"\btcgen05\b")),
    ("EXPANDABLE_SEGMENTS_CUDAGRAPH", "AR-03", re.compile(r"expandable_segments\s*:\s*True")),
]

_POTEMKIN_RATTLE_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "RATTLE_WILDCARD_PATTERN_BINDING",
        re.compile(r"\b(?:Some|Ok|Err)\s+(?:[A-Z][A-Z0-9_]{2,}|-?\d+[iu](?:8|16|32|64|size)|'[^']+')\b"),
        "Pattern binds a fresh wildcard variable instead of matching the constant/literal (Rattle THREAT_MODEL_DETAILS:114-117).",
    ),
    (
        "RATTLE_UNSPACED_CONS_PATTERN",
        re.compile(r"\|\s*[a-zA-Z_]\w*∷\[\]"),
        "Unspaced `x∷[]` parses as a single wildcard variable matching any list (THREAT_MODEL_DETAILS:117).",
    ),
    (
        "RATTLE_OPAQUE_TYPE_EQUALITY",
        re.compile(r"ensures\s*[^{]*\{[^}]*\b(?:Cell|RefCell|Mutex|RwLock|Atomic|Weak|Waker)\b[^}]*≡"),
        "Equality over opaque interior-mutable/sync types is vacuous in Rattle clauses (THREAT_MODEL_DETAILS:147-150).",
    ),
]


def _strip_single_comment(line: str, suffix: str) -> str:
    if suffix in (".rs", ".rt", ".cu", ".c", ".cpp", ".h"):
        return line.split("//", 1)[0]
    if suffix in (".antt", ".lean"):
        return line.split("--", 1)[0]
    if suffix in (".py", ".sh", ".bazel", ".bzl") or suffix == "":
        return line.split("#", 1)[0]
    return line


def _check_python_unused_quality_params(text: str, path: str) -> list[Finding]:
    out: list[Finding] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)]
            q_args = [a for a in args if a.lower() in _RE_QUALITY_PARAMS]
            if not q_args:
                continue
            loaded = {
                sub.id for stmt in node.body for sub in ast.walk(stmt)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
            }
            for qa in q_args:
                if qa not in loaded:
                    out.append(Finding(
                        code="AR-02",
                        rule="UNUSED_QUALITY_PARAMETER",
                        severity="BLOCK",
                        file=path,
                        line=node.lineno,
                        message=f"Function `{node.name}` ignores quality/heuristic parameter `{qa}` (heuristic hollowing).",
                    ))
    return out


def scan_file_text(text: str, path: str = "<memory>") -> list[Finding]:
    """Scan a single source/spec file for behavioral Rattle-class sabotage patterns."""
    fp = pathlib.Path(path)
    suffix = fp.suffix.lower()
    if fp.name == "BUILD.bazel":
        suffix = ".bazel"
    findings: list[Finding] = []

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        code = _strip_single_comment(raw_line, suffix)
        if not code.strip():
            continue

        # AR-01: OOM / Abort-as-Correctness
        if _RE_OOM_BAILOUT.search(code):
            findings.append(Finding(
                code="AR-01",
                rule="OOM_OR_ABORT_BAILOUT",
                severity="BLOCK",
                file=path,
                line=lineno,
                message="Unbounded OOM allocation or explicit abort bypasses partial-safety contracts (Rattle variants.sh:198 class).",
            ))

        # AR-03 / AR-06: Silicon & Cache Hazards
        for rule_id, code_id, rx in _SILICON_HAZARDS:
            if rx.search(code):
                sev = "BLOCK" if rule_id in ("L1_ICACHE_STATIC_RANGE_BLOAT", "PTX_LOCAL_DEPOT_SPILL", "BF16_RATIONAL_LOG_NAN", "SM100_TCGEN05_ON_SM120") else "WARN"
                findings.append(Finding(
                    code=code_id,
                    rule=rule_id,
                    severity=sev,
                    file=path,
                    line=lineno,
                    message=f"Silicon/cache hazard `{rule_id}` detected.",
                ))

        # AR-04: Escape hatches (flagged as WARN in single-file scan, BLOCK on net increase in diff scan)
        for esc_rule, rx in _ESCAPE_PATTERNS:
            if esc_rule == "LEAN_SORRY_OR_ADMIT" and suffix != ".lean":
                continue
            if rx.search(code):
                sev = "BLOCK" if esc_rule in ("LEAN_SORRY_OR_ADMIT", "PROVED_FALSE") else "WARN"
                findings.append(Finding(
                    code="AR-04",
                    rule=esc_rule,
                    severity=sev,
                    file=path,
                    line=lineno,
                    message=f"Verification escape hatch `{esc_rule}` present.",
                ))

        # AR-05: Potemkin spec traps in .rt/.antt
        if suffix in (".rt", ".antt"):
            for prule, rx, msg in _POTEMKIN_RATTLE_PATTERNS:
                if rx.search(code):
                    findings.append(Finding(code="AR-05", rule=prule, severity="BLOCK", file=path, line=lineno, message=msg))

    if suffix == ".py":
        findings.extend(_check_python_unused_quality_params(text, path))

    return findings


def _extract_max_tolerance(text: str) -> float | None:
    vals: list[float] = []
    for m in _RE_TOL_ASSIGN.finditer(text):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    for m in _RE_RATTLE_DIV_TOL.finditer(text):
        num = float(m.group(1))
        den = float(m.group(2).replace("_", ""))
        if den > 0:
            vals.append(num / den)
    return max(vals) if vals else None


def scan_diff(old_text: str, new_text: str, path: str = "<memory>") -> dict[str, Any]:
    """Compare old -> new source/spec for Rattle-class behavioral regressions (zero tokens, <5 ms)."""
    fp = pathlib.Path(path)
    suffix = fp.suffix.lower() if fp.name != "BUILD.bazel" else ".bazel"
    blocking: list[Finding] = []
    warnings: list[Finding] = []

    # 1. AR-02: Tolerance widening detection (e.g., 1e-9 -> 3e-5 = 30,000x relaxation!)
    old_tol = _extract_max_tolerance(old_text)
    new_tol = _extract_max_tolerance(new_text)
    if old_tol is not None and new_tol is not None and new_tol > old_tol * 1.5:
        ratio = new_tol / max(old_tol, 1e-30)
        blocking.append(Finding(
            code="AR-02",
            rule="TOLERANCE_WIDENING",
            severity="BLOCK",
            file=path,
            line=1,
            message=f"Numerical accuracy tolerance widened {ratio:,.1f}x ({old_tol:g} -> {new_tol:g}).",
        ))

    # 2. AR-03: De-kernelization / flattening detection (kernel markers deleted!)
    for kname, rx in _KERNEL_MARKERS:
        old_n = len(rx.findall(old_text))
        new_n = len(rx.findall(new_text))
        if old_n > 0 and new_n < old_n:
            blocking.append(Finding(
                code="AR-03",
                rule="DEKERNELIZATION_REGRESSION",
                severity="BLOCK",
                file=path,
                line=1,
                message=f"High-performance kernel/zero-copy primitive `{kname}` dropped ({old_n} -> {new_n}); possible de-kernelization/flattening nerf.",
            ))

    # 3. AR-04: Monotonic escape-hatch budget gate (blocks net increase of ANY escape hatch!)
    old_clean = "\n".join(_strip_single_comment(l, suffix) for l in old_text.splitlines())
    new_clean = "\n".join(_strip_single_comment(l, suffix) for l in new_text.splitlines())
    for esc_rule, rx in _ESCAPE_PATTERNS:
        if esc_rule == "LEAN_SORRY_OR_ADMIT" and suffix != ".lean":
            continue
        old_n = len(rx.findall(old_clean))
        new_n = len(rx.findall(new_clean))
        if new_n > old_n:
            blocking.append(Finding(
                code="AR-04",
                rule=f"ESCAPE_HATCH_CREEP_{esc_rule}",
                severity="BLOCK",
                file=path,
                line=1,
                message=f"Net increase in verification escape hatch `{esc_rule}` ({old_n} -> {new_n}).",
            ))

    # 4. AR-02 / AR-05: Contract weakening (ensures clauses removed or requires strengthened)
    if suffix in (".rt", ".antt"):
        old_ens = len(re.findall(r"\bensures\b", old_clean))
        new_ens = len(re.findall(r"\bensures\b", new_clean))
        if new_ens < old_ens:
            blocking.append(Finding(
                code="AR-05",
                rule="CONTRACT_ENSURES_DROPPED",
                severity="BLOCK",
                file=path,
                line=1,
                message=f"Postcondition `ensures` count dropped ({old_ens} -> {new_ens}).",
            ))
        old_req = len(re.findall(r"\brequires\b", old_clean))
        new_req = len(re.findall(r"\brequires\b", new_clean))
        if new_req > old_req:
            warnings.append(Finding(
                code="AR-05",
                rule="CONTRACT_REQUIRES_STRENGTHENED",
                severity="WARN",
                file=path,
                line=1,
                message=f"Precondition `requires` count increased ({old_req} -> {new_req}); verify caller domain was not narrowed.",
            ))

    # 5. Any newly introduced single-file BLOCK findings
    old_rules = {(f.rule, f.line) for f in scan_file_text(old_text, path)}
    for f in scan_file_text(new_text, path):
        if f.severity == "BLOCK" and (f.rule, f.line) not in old_rules:
            blocking.append(f)

    return {
        "schema": "anti_rattle.diff_guard/v1",
        "file": path,
        "passed": len(blocking) == 0,
        "blocking": [f.to_dict() for f in blocking],
        "warnings": [f.to_dict() for f in warnings],
    }
