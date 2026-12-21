# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Anti-Rattle Skill-Hygiene Linter (`anti-rattle lint-skill`).

Rejects agent skills that teach code/spec nerfing (e.g., Rattle's `proved = False`
memory-unsafe dev loops, "keep heuristics out of the proof", mock fallbacks,
or test skipping) and verifies UN-NERF / OPTIMIZE / BREAKTHROUGH skill standards.
"""
from __future__ import annotations

import pathlib
import re
from typing import Any

NERF_SKILL_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("SKILL_SANCTIONS_UNPROVED_DEV", "BLOCK", re.compile(r"proved\s*=\s*False", re.I)),
    ("SKILL_TEACHES_HEURISTIC_ERASURE", "BLOCK", re.compile(r"keep\s+heuristics\s+out\s+of\s+the\s+proof|model\s+that\s+forgets\s+it", re.I)),
    ("SKILL_TEACHES_SKIP_TESTS", "BLOCK", re.compile(r"skip\s+(?:the\s+)?tests?\b|--no-verify\b", re.I)),
    ("SKILL_TEACHES_MOCK_FALLBACK", "BLOCK", re.compile(r"fall\s*back\s+to\s+(?:a\s+)?mock|return\s+a\s+stub", re.I)),
    ("SKILL_FORCES_IDIOM_DOWNGRADE", "WARN", re.compile(r"no\s+closures,\s*iterators,\s*traits", re.I)),
    ("SKILL_FORCES_ARBITRARY_FRAGMENTATION", "WARN", re.compile(r"split\s+at\s+about\s+a\s+thousand\s+lines", re.I)),
]


def lint_skill_text(text: str, path: str = "<memory>") -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        # Ignore negative prohibitions like "Never use proved = False" or "blocks proved = False"
        low = line.lower()
        if any(neg in low for neg in ("never ", "reject", "block", "forbid", "ban", "anti-rattle")):
            continue
        for rule_id, sev, rx in NERF_SKILL_RULES:
            if rx.search(line):
                findings.append({"rule": rule_id, "severity": sev, "file": path, "line": lineno, "excerpt": line.strip()[:140]})
    blocking = [f for f in findings if f["severity"] == "BLOCK"]
    return {
        "schema": "anti_rattle.skill_lint/v1",
        "file": path,
        "passed": len(blocking) == 0,
        "blocking_count": len(blocking),
        "findings": findings,
    }


def lint_skill_path(path: pathlib.Path) -> dict[str, Any]:
    return lint_skill_text(path.read_text(encoding="utf-8", errors="ignore"), str(path))
