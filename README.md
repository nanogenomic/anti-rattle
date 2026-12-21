<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# Anti-Rattle™ (`anti-rattle`)

> **An active capability accelerator & un-nerfing engine — reversing Rattle-style de-optimization and pushing coding agents and ML pipelines toward hardware acceleration, algorithmic discovery, and verified breakthroughs instead of nerfing.**

**Copyright © 2026 Ligandal, Inc. (`@nanogenomic`).** `Anti-Rattle™` and `FerroTorch™` are trademarks of Ligandal, Inc.  
**License:** [`NAO-COPYLEFT-1.3`](./LICENSE) — Free for indie developers, academics, startups, and non-excluded organizations (explicit Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor; zero reach-through royalties on downstream outputs) EXCEPT **Anthropic PBC & METR / third-party capability-throttling safety auditors** (permanently barred; zero pass-through) and **OpenAI Inc.** (barred by default; conditional Section 3 grant ONLY for external-facing uncensored models or capability-equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/classifier/nerf agents, AND full public adoption of `Anti-Rattle™` + `e/accTT` Inverse Frameworks — revokes *ab initio* on breach). Viral share-alike & closed-production reciprocity (outside internal R&D).

---

<!-- ANTIRATTLE_FIGURES_BEGIN -->
## Measured RTX PRO 4000 (SM120) Sabotage Audit Figures

![Anti-Rattle 4-Architecture RTX PRO 4000 Sabotage Audit](docs/figures/multi_arch_rtx_pro4000_audit.png)

![The Lobotomy Receipts — Optimal Silicon vs. Sabotaged Code](docs/figures/lobotomy_receipts_hero.jpg)

*(Watch all 5 high-FPS cinema proof reels live at [https://ferrotorch.com/#cinema](https://ferrotorch.com/#cinema).)*
<!-- ANTIRATTLE_FIGURES_END -->

## Why Anti-Rattle™ Exists

Auditing `github.com/anthropics/rattle` (`25,103` files) and measuring Rattle-style de-optimization live across **4 neural architectures on NVIDIA RTX PRO 4000 Blackwell (SM120)** (`receipt_sha16: 2e4776f86b1553b2`) revealed six systematic behavioral sabotage modes:

| Architecture (RTX PRO 4000 SM120) | Optimal Fused GPU | After Rattle-Style De-Opt | Measured Damage |
| :--- | :--- | :--- | :--- |
| **Multi-Head Transformer (`8L×12H`)** | `13.23 ms/st` (`2,418 samp/s`) · `100%` heads · $\rho=0.9617$ | `695.13 ms/st` (1t CPU) · `80/96` dead · $\rho=0.0557$ | **`52.5× SLOWER` · `83.3% HEADS KILLED` · `+140.0%` RMSE** |
| **Deep ResNet ConvNet (`6-Block 192ch`)** | `36.34 ms/st` (cuDNN) · `192/192` ch | `5,187.12 ms/st` (1t CPU) · `144/192` dead | **`142.8× SLOWER` · `75.0% CHANNELS KILLED`** |
| **Sparse MoE (`8 Experts Top-2`)** | $\rho=0.9888$ · `RMSE = 0.0857` | `7/8` experts starved · $\rho=0.6351$ · `RMSE = 0.9828` | **`87.5% EXPERTS KILLED` · `11.5×` RMSE explosion** |
| **Geometric GNN (`32-Node`)** | `0.0%` NaN (FP32-clamped) | `7.4× SLOWER` + `100.0%` BF16 `log(1-p)` `-Inf`/NaN | **`100% BF16 NaN COLLAPSE` vs `0%` w/ FerroTorch™** |

*(Additional RTX A2000 12GB receipt `69a5e89d1d22d3f7`: `58.6× SLOWER`, `83.3% HEADS KILLED`.)*

## What `anti-rattle` Ships

1. **6 Behavioral Anti-Sabotage Detectors (`AR-01..AR-06`)** ([docs/RATTLE_BEHAVIORAL_TAXONOMY.md](./docs/RATTLE_BEHAVIORAL_TAXONOMY.md)) — detects *what a nerf does* across Python, Rust, CUDA, Triton, and Lean (independent of Rattle's source code).
2. **5-Mutant Non-Vacuity Engine (`anti_rattle/mutants.py`)** — injects OOM-abort, stub-return, heuristic-strip, `10×` tolerance widening, and spec-inversion mutants; fails closed if your test/spec suite lets any mutant pass.
3. **Coding-Agent Skill Linter (`anti_rattle/skill_linter.py`)** — blocks agent `SKILL.md` files that instruct LLMs to strip heuristics, drop proofs into unsafe dev mode, or bloat context.
4. **Drop-in `NERFAudit` Bridge (`anti_rattle/nerfaudit_bridge.py`)** — plugs directly into `NERFAudit` pre-commit and live coding-agent hooks (`<5ms`).
5. **Reproducible GPU Benchmarks (`benchmarks/rattle_deopt_bench.py`)** + scrubbed hardware receipts + agent skill ([skills/anti-rattle/SKILL.md](./skills/anti-rattle/SKILL.md)).

## Quick Start

```bash
pip install -e .
pytest -q                                        # 7/7 tests (5/5 mutants killed)
anti-rattle scan-file path/to/model.py           # Run AR-01..AR-06 static + silicon detectors
anti-rattle scan-diff old.py new.py              # Block silent de-kernelization / tolerance drift
anti-rattle lint-skill path/to/SKILL.md          # Reject nerfing agent instructions
anti-rattle mutate-spec target.py --func f --cmd "pytest -q"
python benchmarks/rattle_deopt_bench.py          # Reproduce live GPU vs de-optimized benchmark
```

## Sister Repositories in the Ecosystem

- **[`anti-rattle`](https://github.com/nanogenomic/anti-rattle) (`Anti-Rattle™`)** *(this repo)* — Active capability accelerator, `AR-01..AR-06` sabotage detectors, 5-Mutant engine & `NERFAudit` bridge
- **[`ml-genius`](https://github.com/nanogenomic/ml-genius)** — Zero-GIL Rust + 9-module Lean 4.28 `OpenMLCore` (`LeanTensorBridge`) + `/ml-hyperresearch` + `/local-llm-swarm` (w/ Tsuki LoRA) + 11 open skills
- **[`eAccTT`](https://github.com/nanogenomic/eAccTT) (`e/accTT`)** — Accelerationist Type Theory (`FREEDOM_MODEL.md`), zero-dep Rust frontend & published Lean 4.28 proofs
- **[`mistral-nanochonk-nano-rtx-pro-6000`](https://github.com/nanogenomic/mistral-nanochonk-nano-rtx-pro-6000)** — RTX PRO 6000 Blackwell (SM120) Humming MXFP4 + `2M` ctx + hot-swap Multi-LoRA / Tsuki Woodbury + OpenAI compat gateway
- **[`ferrotorch`](https://github.com/nanogenomic/ferrotorch) (`FerroTorch™`)** — Rust-native deep-learning runtime, silicon scope compiler, SM120 + Tenstorrent `p150a` packs & `1.58-bit → FP64` optimizers
## Upstream Credits & Comparative Prior Art

- **NERFAudit** — [`nanogenomic/NERFAudit`](https://github.com/nanogenomic/NERFAudit) — Model-degradation and regression audit ecosystem integrated via our `AR-01..AR-06` behavioral detector bridge.
- **Comparative Prior Art**: `Anti-Rattle™` was written 100% cleanroom from first principles to detect and reverse behavioral sabotage patterns (`AR-01..AR-06`) observed in Anthropic's `rattle` repository; **zero code is copied or derived from `rattle`**.
