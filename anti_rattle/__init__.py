# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Open Anti-Rattle: Behavioral Rattle-Class Sabotage Detection (AR-01..AR-06),
5-Mutant Non-Vacuity Engine, Skill Linter, and NERFAudit Bridge."""

from .behavioral_detectors import Finding, scan_diff, scan_file_text
from .mutants import MutantResult, run_non_vacuity_matrix
from .skill_linter import lint_skill_text
from .rattle_auditor import audit_rattle_repo

__all__ = [
    "Finding",
    "MutantResult",
    "audit_rattle_repo",
    "lint_skill_text",
    "run_non_vacuity_matrix",
    "scan_diff",
    "scan_file_text",
]
