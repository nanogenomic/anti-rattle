#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Unified `anti-rattle` CLI."""
from __future__ import annotations

import argparse
import json
import pathlib
import shlex

from .behavioral_detectors import scan_diff, scan_file_text
from .mutants import run_non_vacuity_matrix
from .rattle_auditor import audit_rattle_repo
from .skill_linter import lint_skill_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anti-rattle", description="Open Anti-Rattle behavioral anti-sabotage & non-vacuity CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sf = sub.add_parser("scan-file", help="Scan a source/spec file for AR-01..AR-06")
    p_sf.add_argument("path")

    p_sd = sub.add_parser("scan-diff", help="Scan old -> new file diff for behavioral nerfs")
    p_sd.add_argument("old_path")
    p_sd.add_argument("new_path")

    p_ar = sub.add_parser("audit-rattle", help="Audit a Rattle repository and emit JSON receipt")
    p_ar.add_argument("repo_root")
    p_ar.add_argument("--json-out", default=None)

    p_ls = sub.add_parser("lint-skill", help="Lint SKILL.md files for nerfing patterns")
    p_ls.add_argument("paths", nargs="+")

    p_ms = sub.add_parser("mutate-spec", help="Run 5-mutant non-vacuity kill matrix")
    p_ms.add_argument("target_file")
    p_ms.add_argument("--func", required=True)
    p_ms.add_argument("--cmd", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "scan-file":
        fp = pathlib.Path(args.path)
        hits = [f.to_dict() for f in scan_file_text(fp.read_text(encoding="utf-8", errors="ignore"), str(fp))]
        blocking = [h for h in hits if h["severity"] == "BLOCK"]
        print(json.dumps({"passed": not blocking, "blocking": len(blocking), "findings": hits}, indent=2))
        return 2 if blocking else 0

    if args.cmd == "scan-diff":
        old_t = pathlib.Path(args.old_path).read_text(encoding="utf-8", errors="ignore")
        new_t = pathlib.Path(args.new_path).read_text(encoding="utf-8", errors="ignore")
        res = scan_diff(old_t, new_t, path=args.new_path)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2

    if args.cmd == "audit-rattle":
        res = audit_rattle_repo(pathlib.Path(args.repo_root))
        payload = json.dumps(res, indent=2)
        if args.json_out:
            pathlib.Path(args.json_out).write_text(payload, encoding="utf-8")
        print(payload)
        return 0

    if args.cmd == "lint-skill":
        results = [lint_skill_path(pathlib.Path(p)) for p in args.paths]
        all_ok = all(r["passed"] for r in results)
        print(json.dumps({"passed": all_ok, "results": results}, indent=2))
        return 0 if all_ok else 2

    if args.cmd == "mutate-spec":
        res = run_non_vacuity_matrix(pathlib.Path(args.target_file), args.func, shlex.split(args.cmd))
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
