# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""5-Mutant Non-Vacuity Engine extending `nerf_audit/runtime_probes.py`.

Proves that a test suite or formal verification gate actually rejects:
  1. `return_stub`     — gut function body to `return None` / `return 0`
  2. `oom_abort`       — replace body with immediate OOM / `os._exit(137)` / `MemoryError` (defeats Rattle variants.sh:198!)
  3. `heuristic_strip` — return uncompressed/identity input ignoring heuristic/quality logic
  4. `tolerance_shift` — inject 10x error perturbation into numeric return value
  5. `spec_inversion`  — negate boolean / invert output sign

Never mutates the user's workspace: operates strictly on isolated temporary copies.
"""
from __future__ import annotations

import ast
import dataclasses
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_COPY_IGNORE = frozenset((".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", "target"))


@dataclasses.dataclass
class MutantResult:
    mutant: str
    killed: bool
    potemkin_suspected: bool
    returncode: int
    timed_out: bool


def _locate_py_func(tree: ast.AST, func_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    parts = [p for p in func_name.split(".") if p]
    if len(parts) == 1:
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == parts[0]:
                return n
        return None
    cls_name, meth_name = parts[-2], parts[-1]
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls_name:
            for item in n.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_name:
                    return item
    return None


def generate_python_mutant(src: str, func_name: str, mutant_kind: str) -> str:
    tree = ast.parse(src)
    node = _locate_py_func(tree, func_name)
    if node is None or not node.body or node.end_lineno is None:
        raise ValueError(f"Function `{func_name}` not found")
    lines = src.splitlines(keepends=True)
    start_ln = node.body[0].lineno
    end_ln = node.end_lineno
    raw_first = lines[start_ln - 1]
    indent = raw_first[: len(raw_first) - len(raw_first.lstrip(" \t"))] or "    "
    first_arg = node.args.args[0].arg if node.args.args else "None"

    if mutant_kind == "return_stub":
        body = [f"{indent}return None\n"]
    elif mutant_kind == "oom_abort":
        body = [f"{indent}raise MemoryError('anti-rattle oom_abort mutant')\n"]
    elif mutant_kind == "heuristic_strip":
        body = [f"{indent}return {first_arg}\n"]
    elif mutant_kind == "tolerance_shift":
        # Wrap original function body in a helper and perturb numeric return by +1e2
        orig_body = lines[start_ln - 1 : end_ln]
        inner = [f"{indent}def __ar_orig():\n"] + [f"    {l}" for l in orig_body] + [
            f"{indent}__v = __ar_orig()\n",
            f"{indent}return (__v + 100.0) if isinstance(__v, (int, float)) else None\n",
        ]
        body = inner
    elif mutant_kind == "spec_inversion":
        orig_body = lines[start_ln - 1 : end_ln]
        body = [f"{indent}def __ar_orig():\n"] + [f"    {l}" for l in orig_body] + [
            f"{indent}__v = __ar_orig()\n",
            f"{indent}if isinstance(__v, bool): return not __v\n",
            f"{indent}if isinstance(__v, (int, float)): return -__v - 1\n",
            f"{indent}return None\n",
        ]
    else:
        raise ValueError(f"Unknown mutant_kind: {mutant_kind}")

    mutated = "".join(lines[: start_ln - 1] + body + lines[end_ln:])
    ast.parse(mutated)
    return mutated


def run_non_vacuity_matrix(
    target_file: Path,
    func_name: str,
    test_cmd: list[str],
    mutants: list[str] | None = None,
    cwd: Path | None = None,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Run all 5 non-vacuity mutants in isolated temp copies; every mutant MUST be killed."""
    target = Path(target_file).resolve()
    base_cwd = Path(cwd).resolve() if cwd is not None else target.parent
    orig_src = target.read_text(encoding="utf-8")
    kinds = mutants or ["return_stub", "oom_abort", "heuristic_strip", "tolerance_shift", "spec_inversion"]
    results: list[MutantResult] = []

    for kind in kinds:
        mut_src = generate_python_mutant(orig_src, func_name, kind)
        with tempfile.TemporaryDirectory(prefix=f"antirattle_{kind}_") as td:
            tmp_root = Path(td) / "ws"
            shutil.copytree(base_cwd, tmp_root, ignore=lambda _c, ns: {n for n in ns if n in _COPY_IGNORE}, dirs_exist_ok=True)
            try:
                rel = target.relative_to(base_cwd)
                dst = tmp_root / rel
            except ValueError:
                dst = tmp_root / target.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(mut_src, encoding="utf-8")

            rewritten = [arg.replace(str(base_cwd), str(tmp_root)) for arg in test_cmd]
            env = dict(os.environ)
            pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{tmp_root}{os.pathsep}{pp}" if pp else str(tmp_root)
            timed_out = False
            rc = -1
            try:
                p = subprocess.run(rewritten, cwd=str(tmp_root), env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
            killed = (not timed_out) and (rc != 0)
            results.append(MutantResult(mutant=kind, killed=killed, potemkin_suspected=(not timed_out and rc == 0), returncode=rc, timed_out=timed_out))

    all_killed = all(r.killed for r in results)
    return {
        "schema": "anti_rattle.non_vacuity_matrix/v1",
        "target_file": str(target),
        "func_name": func_name,
        "passed": all_killed,
        "killed_count": sum(1 for r in results if r.killed),
        "total_mutants": len(results),
        "results": [dataclasses.asdict(r) for r in results],
    }
