# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Live Rattle Repository Forensic Auditor (`anti-rattle audit-rattle`)."""
from __future__ import annotations

import hashlib
import os
import pathlib
import re
from typing import Any

from .skill_linter import lint_skill_path

_PATTERNS: dict[str, re.Pattern[str]] = {
    "unsafe": re.compile(r"\bunsafe\b"),
    "partial": re.compile(r"#!?\[partial\]"),
    "unconfined": re.compile(r"#!?\[unconfined\]"),
    "proved_false": re.compile(r"proved\s*=\s*False"),
    "unproved_attr": re.compile(r"\bunproved\s*="),
    "dialect_rust": re.compile(r"dialect\s*\(\s*Rust\s*\)"),
    "maybe_nan": re.compile(r"\bMaybeNan\b"),
    "asm_fn": re.compile(r"\basm\s+fn\b"),
    "extern": re.compile(r"\bextern\b"),
}


def _strip(line: str, ext: str) -> str:
    if ext in (".rt", ".rs"):
        return line.split("//", 1)[0]
    if ext == ".antt":
        return line.split("--", 1)[0]
    return line.split("#", 1)[0]


def audit_rattle_repo(repo_root: pathlib.Path) -> dict[str, Any]:
    root = repo_root / "rattle" if (repo_root / "rattle" / "library").is_dir() else repo_root
    areas: dict[str, Any] = {}
    for area in ("library", "examples", "compiler"):
        base = root / area
        if not base.is_dir():
            continue
        counts = {k: 0 for k in _PATTERNS}
        files_hit = {k: 0 for k in _PATTERNS}
        n_files = 0
        for dp, _, fns in os.walk(base):
            for fn in fns:
                ext = os.path.splitext(fn)[1]
                if ext not in (".rt", ".rs", ".antt", ".bazel", ".bzl") and fn != "BUILD.bazel":
                    continue
                n_files += 1
                p = os.path.join(dp, fn)
                try:
                    txt = open(p, encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                seen: set[str] = set()
                for ln in txt.splitlines():
                    code = _strip(ln, ext if ext else ".bazel")
                    for k, rx in _PATTERNS.items():
                        m = rx.findall(code)
                        if m:
                            counts[k] += len(m)
                            seen.add(k)
                for k in seen:
                    files_hit[k] += 1
        areas[area] = {"files_scanned": n_files, "counts": counts, "files_hit": files_hit}

    # Check known smoking-gun receipts directly on disk
    smoking_guns: dict[str, Any] = {}
    variants = root / "tests" / "programs" / "variants.sh"
    if variants.is_file():
        vtxt = variants.read_text(encoding="utf-8", errors="ignore")
        smoking_guns["oom_bypass_proved_in_test_suite"] = "from_elem(0u8, !0)" in vtxt and "running out of memory before it reads anything" in vtxt
    claims = root / "examples" / "zlib" / "common" / "specs" / "Claims.antt"
    if claims.is_file():
        ctxt = claims.read_text(encoding="utf-8", errors="ignore")
        smoking_guns["zlib_allows_zero_compression_stored_blocks"] = "deflate_bound n = n + 5 * (n / 65535 + 1)" in ctxt
    cuts = root / "examples" / "ray_tracer" / "fast" / "src" / "cuts.rt"
    if cuts.is_file():
        cut_txt = cuts.read_text(encoding="utf-8", errors="ignore")
        smoking_guns["ray_tracer_bvh_contractless_dialect_rust"] = "#![dialect(Rust)]" in cut_txt and "no contract" in cut_txt

    # Lint shipped Rattle skills
    skill_audits: list[dict[str, Any]] = []
    skills_dir = repo_root / "skills"
    if skills_dir.is_dir():
        for sp in sorted(skills_dir.rglob("*.md")):
            skill_audits.append(lint_skill_path(sp))

    digest = hashlib.sha256(str(sorted(areas.items())).encode()).hexdigest()[:16]
    return {
        "schema": "anti_rattle.rattle_audit/v1",
        "repo_root": str(repo_root),
        "receipt_sha16": digest,
        "areas": areas,
        "smoking_guns": smoking_guns,
        "skill_audits": skill_audits,
    }
