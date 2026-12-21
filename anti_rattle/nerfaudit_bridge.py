# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Drop-in bridge extending `nanogenomic/NERFAudit` v1.3.0 with Anti-Rattle AR-01..AR-06."""
from __future__ import annotations

from typing import Any

from .behavioral_detectors import scan_diff


def check_edit_with_antirattle(
    path: str,
    old_text: str,
    new_text: str,
    nerfaudit_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge Anti-Rattle AR-01..AR-06 diff findings cleanly into a NERFAudit `check_edit_guard` result."""
    ar = scan_diff(old_text, new_text, path=path)
    base = dict(nerfaudit_result) if nerfaudit_result is not None else {"passed": True, "blocking": [], "warnings": []}
    merged_blocking = list(base.get("blocking", [])) + [
        f"[{f['code']}:{f['rule']}] {f['message']}" for f in ar["blocking"]
    ]
    merged_warnings = list(base.get("warnings", [])) + [
        f"[{f['code']}:{f['rule']}] {f['message']}" for f in ar["warnings"]
    ]
    base["blocking"] = merged_blocking
    base["warnings"] = merged_warnings
    base["passed"] = len(merged_blocking) == 0
    base["anti_rattle"] = ar
    return base
