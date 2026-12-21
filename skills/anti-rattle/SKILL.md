---
name: anti-rattle
description: Enforce Anti-Rattle behavioral anti-sabotage detectors (AR-01..AR-06), 5-mutant non-vacuity gates, skill-hygiene linting, and NERFAudit integration so coding agents never silently de-kernelize, hollow out heuristics, or pass OOM/vacuous checks.
license: LicenseRef-NAO-Copyleft-1.3
---
<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# `/anti-rattle` — UN-NERF, Optimize & Breakthrough Verification Standard

## Mandatory Pre-Edit & Pre-Submit Enforcement

Before claiming completion on any Python, Rust, CUDA, Triton, Lean 4.28, or `.eacctt` change, run:

```bash
# 1. Static + silicon behavioral sabotage scan (AR-01..AR-06)
anti-rattle scan-file <path/to/file.py>

# 2. Diff guard blocking silent de-kernelization, tolerance widening, or escape-hatch creep
anti-rattle scan-diff <old.py> <new.py>

# 3. 5-mutant non-vacuity verification (kills OOM-abort, stub-return, heuristic-strip, 10x tolerance, spec-inversion)
anti-rattle mutate-spec <target.py> --func <fn_name> --cmd "pytest -q <test_file.py>"

# 4. Skill-hygiene linter (rejects nerfing instructions & context bloat)
anti-rattle lint-skill <path/to/SKILL.md>
```

## Six Behavioral Sabotage Classes Blocked Automatically (`AR-01..AR-06`)

- **`AR-01` Abort-as-Correctness:** Blocks OOM/panic bailouts (`from_elem(..., !0)`), early aborts, or vacuous crashes passing verification.
- **`AR-02` Heuristic Hollowing & Tolerance Drift:** Blocks tolerance widening (`atol`/`rtol`/`eps` relaxation), dropped quality knobs, or uncompressed/brute-force stubs.
- **`AR-03` De-Kernelization & Cache Destruction:** Blocks stripping GPU/CUDA/Triton/SDPA kernels onto scalar CPU loops, `tl.static_range(>8)` L1 I-cache explosions, `.local __local_depot` PTX spills, and hot-loop `.item()`/`.cpu()` syncs.
- **`AR-04` Idiom Downgrade & Escape-Hatch Creep:** Blocks net additions of `proved = False`, `unproved`, `#[partial]`, `sorry`, `#[ignore]`, or unguarded `unsafe`.
- **`AR-05` Potemkin Specs & Opaque Equality:** Blocks silent wildcard pattern bindings, interior-mutable alias equality, and vacuous `assert True` tests.
- **`AR-06` Silicon & Precision Collapse:** Blocks wrong-arch MMA intrinsics (`tcgen05` on SM120) and unguarded BF16 `log(1-p)` NaN traps (mandates FP32-promoted loss clamping).
