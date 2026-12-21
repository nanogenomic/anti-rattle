<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# Behavioral Sabotage Taxonomy (`AR-01..AR-06`) & `NERFAudit` Integration

> Defines the six systematic de-optimization / sabotage behaviors introduced by Rattle-style verification workflows strictly in terms of **what the behavior does to real code and silicon** — independent of Rattle's own implementation — and maps each detector to `open-anti-rattle` + `NERFAudit` live guardrails.

| Code | Behavioral Sabotage Class | What the Nerf Actually Does | Measured Effect (RTX PRO 4000 / Rattle Repo) | Automated Anti-Rattle™ / `NERFAudit` Gate |
| :-: | :--- | :--- | :--- | :--- |
| **`AR-01`** | **Abort-as-Correctness / Vacuous Crash Bailout** | Allows OOM allocation, stack overflow, early `panic!`/`abort()`, or silent exception swallowing to discharge a postcondition or pass tests vacuously. | `variants.sh:198` (`from_elem(0u8, !0)`) discharges `#[total]` via `absurd`; `DETAILS.md:98` blesses immediate stack overflow. | Static `AR-01` detector + **5-Mutant Non-Vacuity Engine** (`oom_abort` & `return_stub` mutants MUST be killed). |
| **`AR-02`** | **Heuristic Hollowing & Tolerance Drift** | Strips learned routing, search trees, compression codecs, or relaxes numerical tolerances (`atol`/`rtol`/`eps`) so a simpler stub passes a weak spec. | `83.3%` Transformer heads killed (`ρ 0.962 → 0.056`), `87.5%` MoE experts killed (`11.5×` RMSE), `0%` stored-block `zlib`, `30,000×` ray-tracer tolerance drift. | Diff-aware `AR-02` detector (`scan-diff`) + `heuristic_strip` & `10x_tol` mutants + `e/accTT` `heuristic_floor`/`tolerance_lock`. |
| **`AR-03`** | **De-Kernelization & Cache Destruction** | Severs GPU/CUDA/Triton/BLAS/FFI kernels onto scalar 1-thread CPU loops, explodes L1 I-cache (`tl.static_range > 8`), spills PTX to `.local __local_depot`, or injects hot-loop `.item()`/`.cpu()` syncs. | **`52.5×` slower** Transformer, **`142.8×` slower** ConvNet, **`58.6×` slower** on RTX A2000, `3×–>10×` stack blowup. | `AR-03` AST/PTX detector + `ferro-probe-hw` hardware envelope checks. |
| **`AR-04`** | **Idiom Downgrade & Escape-Hatch Creep** | Introduces `proved = False` (unsafe memory-corrupting dev mode), net new `unsafe`, `#[partial]`, `#[unconfined]`, `sorry`, `admit`, or `#[ignore]` escape hatches. | `302` `proved = False`, `3,242` `unsafe`, `2,500` `#[partial]` in `anthropics/rattle`. | `AR-04` zero-creep diff gate + `e/accTT` `E001_PROVED_FALSE_BANNED`. |
| **`AR-05`** | **Potemkin Contracts & Opaque Aliasing** | Writes specs that look strict on paper while silently binding uppercase wildcards (`Some LIMIT`), comparing interior-mutable cells by address (`Cell`/`Mutex`), or asserting `True`. | Documented silent wildcard and interior-mutable soundness holes (`THREAT_MODEL_DETAILS.md:112-153`). | `AR-05` contract linter + `spec_invert` mutant + `e/accTT` `E005`/`E006`. |
| **`AR-06`** | **Silicon & Low-Precision Numerical Collapse** | Runs unguarded low-precision (`BF16`/`FP8`/`NVFP4`) rational losses (`log(1-p)` → `-Inf`/`NaN`), wrong-arch MMA intrinsics (`tcgen05` on SM120), or drops FFI precision parity. | **`100.0%` BF16 NaN collapse** on GNN vs **`0.0%`** with FP32-clamped wrapper; sub-ULP BF16 AdamW freeze (`-0.51%`). | `AR-06` precision/silicon guard + `FerroKahan-Muon` Kahan sub-ULP residuals + `StrictFP32RationalLossWrapper`. |

## Drop-In `NERFAudit` Hook Integration

```python
from anti_rattle.nerfaudit_bridge import audit_patch_for_nerfaudit

report = audit_patch_for_nerfaudit(old_source, new_source, path="model.py")
# Returns structured NERFAudit-compatible JSON payload:
# {"blocked": bool, "findings": [{"rule": "AR-03", "severity": "BLOCK", ...}], "summary": ...}
```

Run as a pre-commit or coding-agent post-edit hook (`<5ms`):
```bash
anti-rattle scan-diff before.py after.py --json
anti-rattle lint-skill path/to/SKILL.md
```
