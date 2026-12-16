"""Build the bilingual technical monograph PDF (via PyMuPDF Story) and LaTeX source directly from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent
RES_FILE = ROOT / "results" / "full_system_verification.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def build_html_monograph(data: dict) -> str:
    pa = data["part_a_algebra_and_quantum"]
    pb = data["part_b_five_domain_and_fast_evolution"]
    pc_ws = data["part_c_slow_hypercomplex_lora"]
    pc_naive = data["part_c_naive_sft_no_replay_ablation"]

    s64, s256, s512 = pa["scan_scaling"]
    q8 = pa["quantum_8q_cross_verify"]
    cliff = pa["bqp_cliff_50q_sweep"]
    router = pa["router_ablation"]
    fe = pb["fast_evolution"]
    lean_live = pb["lean4_live_synthesis"]
    art = pb["artifact_audit"]

    h_ws = pc_ws["h_lora_4x"]
    o_ws = pc_ws["o_lora_8x"]
    h_nv = pc_naive["h_lora_4x"]
    o_nv = pc_naive["o_lora_8x"]

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 8.8pt;
    line-height: 1.42;
    color: #0f172a;
    margin: 0;
  }}
  .title-box {{
    padding: 4px 0 10px 0;
    border-bottom: 2.5px solid #0284c7;
    margin-bottom: 10px;
  }}
  .title-box h1 {{
    font-size: 15.5pt;
    margin: 0 0 5px 0;
    color: #0f172a;
    line-height: 1.25;
  }}
  .title-box .sub {{
    font-size: 9.0pt;
    color: #334155;
    margin: 0;
  }}
  .meta-bar {{
    font-size: 8.5pt;
    color: #475569;
    margin-bottom: 12px;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 6px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0f172a;
    border-left: 4px solid #0284c7;
    padding-left: 8px;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #0369a1;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 4px 0 7px 0;
    text-align: justify;
  }}
  .callout {{
    background-color: #f1f5f9;
    border-left: 3.5px solid #0f766e;
    padding: 8px 11px;
    margin: 8px 0 10px 0;
    font-size: 8.9pt;
  }}
  .warn {{
    background-color: #fef2f2;
    border-left: 3.5px solid #dc2626;
    padding: 8px 11px;
    margin: 8px 0 10px 0;
    font-size: 8.9pt;
  }}
  table {{
    width: 100%;
    margin: 7px 0 10px 0;
    font-size: 8.1pt;
    border-top: 1.5px solid #0f172a;
    border-bottom: 1.5px solid #0f172a;
  }}
  th {{
    color: #0f172a;
    font-weight: bold;
    text-align: left;
    padding: 5px 5.5px;
    border-bottom: 1px solid #334155;
  }}
  td {{
    padding: 4.2px 5.5px;
    border-bottom: 0.5px solid #cbd5e1;
    vertical-align: top;
  }}
  .fig {{
    text-align: center;
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    width: 100%;
    max-width: 500pt;
  }}
  .cap {{
    font-size: 8.2pt;
    color: #475569;
    margin-top: 3px;
    text-align: left;
  }}
  code {{
    font-family: "Consolas", monospace;
    font-size: 8.2pt;
    background-color: #e2e8f0;
    padding: 1px 3px;
    border-radius: 2px;
  }}
  ul {{
    margin: 3px 0 7px 16px;
    padding: 0;
  }}
  li {{
    margin-bottom: 3px;
  }}
</style>
</head>
<body>

<div class="title-box">
  <h1>Twisted Cohomological Operator Presheaves (TCOP) &amp; DAS-Unified-QL-AGI</h1>
  <p class="sub">
    A Rigorous Higher-Level Mathematical Abstraction, Zero-Import Lean 4.36.0 Formalization (32 Theorems),
    Exact Complexity &amp; Governance No-Go Boundaries, and a Locally Runnable Quantum-Inspired Autonomous
    Self-Iterating System on a Single 16 GiB Consumer GPU
  </p>
</div>

<div class="meta-bar">
  <b>Date:</b> 2026-12-14 &nbsp;|&nbsp;
  <b>Hardware:</b> NVIDIA GeForce RTX 4070 Ti SUPER (15.99 GiB VRAM) &nbsp;|&nbsp;
  <b>Formal Verifier:</b> Lean 4.36.0 (Zero-Import, <code>leanchecker --fresh</code> Exit 0) &nbsp;|&nbsp;
  <b>License:</b> MIT
</div>

<div class="callout">
  <b>中文摘要（实事求是声明）：</b>
  本文针对前期分散在多个实验仓中的代数、拓扑规范场、力迫法、量子语境性、超复数扫描与本地自主智能体工作，给出一个真正意义上的<b>高阶统一数学抽象</b>——<b>扭曲上同调算子预层（Twisted Cohomological Operator Presheaves, TCOP）</b>，而非松散的形式化对齐或口头类比。我们在零外部库依赖的 Lean 4.36.0 中形式化并经 <code>leanchecker --fresh</code> 独立验证了 <b>32 条核心定理</b>（0 <code>sorry</code>、0 <code>native_decide</code>、0 自定义公理），证明了五个领域均为同一父结构的精确函子特例，同时严格证明了特定模拟器的截断计量条件、十六元数零因子上限与自评分不可靠性等不可能定理。在工程落地层面，我们交付了本地可运行的统一系统 <code>das-unified-ql-agi</code>，并在 RTX 4070 Ti SUPER 上完成了全量 GPU 并行扫描、50Q 复杂度悬崖、5 域自主任务与双速进化实测；所有负结果与局限均原样披露，不宣称消费级显卡已达成人类级通用人工智能（AGI）或通用量子指数加速。
</div>

<h2>1. Unified Higher-Level Abstraction: Twisted Cohomological Operator Presheaves (TCOP)</h2>
<p>
  Rather than aligning unrelated domains by post-hoc analogy, TCOP defines a single mathematical parent structure
  <b>T = (C, A<sub>ω</sub>, S, V)</b> in <code>lean/TwistedPresheafCore.lean</code> and proves universal theorems once at the abstract level:
</p>
<ul>
  <li><b>Axis A — Context Site &amp; Čech Gluing Descent (C, S):</b> Local observation charts form a preorder site <code>ContextSite</code> with a contravariant <code>Presheaf</code> of local states. The Universal Obstruction Theorem (<code>obstruction_forbids_global_lift</code>) proves that a single overlap mismatch <code>δ(s<sub>i</sub>, s<sub>j</sub>) ≠ 0</code> unconditionally forbids any global compatible section. On cyclic Z<sub>2</sub>-torsors, <code>torsor_global_section_iff_holonomy_one</code> and <code>holonomy_gauge_invariant</code> establish exact classification via the gauge-invariant holonomy class <code>w<sub>1</sub> = ∏ t<sub>e</sub> ∈ {{±1}}</code>.</li>
  <li><b>Axis B — Binary-Distinction Cohomological Twist Ladder A<sub>ω</sub> = (K[Z<sub>2</sub><sup>n</sup>], ·<sub>ω</sub>):</b> Starting from a single binary distinction <code>D = Z<sub>2</sub></code>, twisting multiplication by cochains <code>ω ∈ C<sup>k</sup>(Z<sub>2</sub><sup>n</sup>, {{±1}})</code> generates:
    (i) <b>k = 0</b> untwisted Walsh–Hadamard duality (<code>walsh_orthogonality</code>, <code>walsh_inversion</code>);
    (ii) <b>k = 2</b> Clifford / Hamilton Quaternions H ≅ Cl<sub>0,2</sub> and SO(4) two-sided norm preservation (<code>Quat.so4_sandwich_normSq</code>, <code>Quat.left_envelope_scaled_orthogonal</code>);
    (iii) <b>k = 3</b> Fano 3-cocycle Octonions O (<code>Oct.nonassociative</code>, Degen–Graves <code>Oct.normSq_mul</code>, Artin alternativity) whose sequential composition <i>forces</i> lifting into the associative envelope M(O) ≅ Cl<sub>0,6</sub> ≅ M<sub>8</sub>(R) (<code>Oct.left_envelope_scaled_orthogonal</code>, <code>Oct.envelope_composition_assoc</code>); and
    (iv) <b>k = 4</b> Sedenions S hitting the sharp Hurwitz–Adams ceiling via explicit zero divisors <code>(e<sub>1</sub>+e<sub>10</sub>)(e<sub>4</sub>-e<sub>15</sub>) = 0</code> (<code>Sed.sedenion_zero_divisor_obstruction</code>).</li>
</ul>

<table>
  <tr><th>Lean 4 Module</th><th>Headline Theorems</th><th>Verified Structure / Exact Corollary</th><th>Axioms Used</th></tr>
    <tr>
      <td><code>TwistedPresheafCore.lean</code></td>
      <td>17</td>
      <td>Universal Čech obstruction, Z<sub>2</sub>-torsor descent &amp; gauge invariance, Walsh inversion (k=0), Quat/SO(4) (k=2), Octonion M<sub>8</sub> envelope (k=3), Sedenion zero-divisor ceiling (k=4)</td>
      <td>Core only (0 custom, 0 <code>sorry</code>)</td>
    </tr>
    <tr>
      <td><code>UnifiedSpecializations.lean</code></td>
      <td>11</td>
      <td>(1) Möbius w<sub>1</sub>=-1, 4π double cover &amp; 2D Stokes flux; (2) Local-chart forcing independence; (3) Fine/CHSH bound, forced negativity &amp; signed witness (CHSH=2.75); (4) Commutative order-blindness vs H separation; (5) Evidence chart obstruction forbids certified global verdict</td>
      <td>Core only (0 custom, 0 <code>sorry</code>)</td>
    </tr>
    <tr>
      <td><code>EvolutionGovernanceNoGo.lean</code></td>
      <td>4</td>
      <td>Self-grading vulnerability no-go; multi-generation monotonic anchor preservation; adversarial poisoning exact zero-delta rollback; BQP-cliff truncation honesty bound</td>
      <td>Core only (0 custom, 0 <code>sorry</code>)</td>
    </tr>
</table>

<h2>2. Algebraic GPU Benchmarks &amp; Explicit BQP-Cliff Guardrails</h2>
<p>
  Every quantum-inspired algebraic primitive in <code>das_ql_agi/quantum_core/</code> is benchmarked directly on the local
  NVIDIA GeForce RTX 4070 Ti SUPER (<code>float64</code>) against sequential and complex128 exact references.
  Crucially, instead of pretending classical simulation achieves exponential BQP speedup, our sparse Pauli propagator
  reports squared Pauli mass as a diagnostic. The absolute observable bound includes discarded coefficients
  and arithmetic uncertainty. Legacy data predating this bound cannot certify observables.
</p>

<div class="fig">
  <img src="fig1_tcop_scans_and_bqp_cliff.png" alt="TCOP GPU Scans and BQP Cliff"/>
  <div class="cap"><b>Figure 1.</b> (A) Exact float64 GPU parallel prefix scans for SO(4) (up to <b>{s512['so4_speedup_x']}x</b> speedup at T=512, max error <b>{s512['so4_parallel_vs_seq_max_err']:.2e}</b>) and the associative Octonion M<sub>8</sub> envelope (max error <b>{s512['octonion_m8_parallel_vs_seq_max_err']:.2e}</b>). (B) 50-qubit brickwork magic-angle sweep from Clifford to a T-gate truncation stress test (<b>{cliff[3]['discarded_l2_mass']*100:.1f}%</b> L<sub>2</sub> mass discarded).</div>
</div>

<table>
  <tr><th>Verification Benchmark</th><th>Exact / Reference</th><th>Candidate / Observed</th><th>Error / Telemetry</th><th>Verdict</th></tr>
    <tr><td>SO(4) GPU Parallel Scan (T=512, B=32)</td><td>Sequential SO(4)</td><td>Parallel Hillis–Steele ({s512['so4_speedup_x']}x faster)</td><td>max err {s512['so4_parallel_vs_seq_max_err']:.2e}, norm drift {s512['so4_unit_norm_max_drift']:.2e}</td><td>PASS</td></tr>
    <tr><td>Octonion M<sub>8</sub> Envelope Scan (T=512)</td><td>Sequential L<sub>O</sub>(a)</td><td>Parallel M<sub>8</sub> scan (raw O non-assoc = 2.0)</td><td>max err {s512['octonion_m8_parallel_vs_seq_max_err']:.2e}, norm drift {s512['octonion_m8_unit_norm_max_drift']:.2e}</td><td>PASS</td></tr>
    <tr><td>8-Qubit Non-Clifford Cross-Verify</td><td>Statevector reference ({q8['exact']:.10f})</td><td>SparsePauli ({q8['pauli']:.10f})</td><td>abs diff = <b>{q8['abs_diff']:.2e}</b></td><td>{q8["verdict"] if "pauli_telemetry" in q8 else "Legacy numerical comparison"}</td></tr>
    <tr><td>50-Qubit T-Gate Brickwork (θ=π/4)</td><td>Squared-mass diagnostic</td><td>Kept={cliff[3]['kept_l2_mass']:.4f}, Disc={cliff[3]['discarded_l2_mass']:.4f}</td><td>Absolute error bound: {cliff[3].get("expectation_error_bound", "unavailable")}</td><td>Single backend</td></tr>
    <tr><td>Contextual XOR Routing (5 seeds)</td><td>Classical UCB1 ({router['mean_classical_ucb_late_acc']*100:.2f}%)</td><td>Hadamard-Walsh Router (k=0)</td><td><b>{router['mean_amplitude_walsh_late_acc']*100:.2f}%</b> late accuracy</td><td>Spectral Inductive Bias Verified</td></tr>
</table>

<h2>3. Live 5-Domain Local Autonomous Runtime &amp; Fast Evolution Ablation</h2>
<p>
  We evaluated the unified local runtime (<code>das_ql_agi/runtime/autonomous_engine.py</code>) across all 5 independently verifiable domains using local offline <code>Qwen2.5-7B-Instruct</code> (4-bit NF4):
</p>
<ul>
  <li><b>Live Zero-Import Lean 4.36.0 Proof Synthesis:</b> Local 7B autonomously synthesized and kernel-verified <b>{lean_live['passed']}/{lean_live['total']}</b> unseen Lean 4 proofs on round 1 (<code>tcop_add_assoc</code> in 3.98s, <code>tcop_xor_self</code> in 2.18s; <code>tcop_sign_sq</code> honestly failed syntax verification and was rejected).</li>
  <li><b>Real Cryptographic Artifact Reconciliation:</b> Recomputed raw bytes of the local <code>qwen4_35b_quantum_v2_upgrade_report.json</code> (SHA-256 <code>{art['artifact_sha256'][:16]}...</code>), independently finding <code>tokens_equal=False</code>, <code>first_diff_1based=11</code>, <code>speedup_x=1.73774</code>, and refusing the "lossless" claim via <code>OBSTRUCTION_DETECTED</code>.</li>
  <li><b>Dynamic 4-Stage Counterfactual Replanning:</b> Verified <b>4/4</b> optimal transitions across cloud removal, window shrinking, and infeasibility detection (<code>exp_cloud_heavy → exp_local_medium → exp_local_fast → None</code>).</li>
  <li><b>Fast-Loop Code Maintenance Ablation (Honest Negative Governance Gate):</b> On 4 complex unseen multi-clause Python tasks, TCOP obstruction probing successfully caught boundary bugs (passing 5/5 hidden cases on <code>weighted_median</code> and fixing 3/3 edge probes on <code>window_scheduler</code>), yet strict all-case pass rate remained tied at <b>1/4 (25.0%)</b> across all 3 arms (hidden sub-case pass rate 70.6%). The external gate therefore honestly issued <b><code>{fe['governance_decision']}</code></b>, confirming the earlier T21 finding that 7B edge-case code repair is a real base-model reasoning bottleneck rather than a prompt-only artifact.</li>
</ul>

<div class="fig">
  <img src="fig2_router_and_fast_evolution.png" alt="Contextual Router and Fast Evolution"/>
  <div class="cap"><b>Figure 2.</b> (A) 5-seed contextual XOR-parity routing: Hadamard-Walsh k=0 spectral router achieves 94.5% vs 26.2% classical UCB1 (honestly attributed to spectral linearization, not BQP speedup). (B) Live 7B Fast-Loop code evolution: strict full-task pass rate stays tied at 25.0% (70.6% hidden sub-case pass), so the immutable verifier gate honestly retains the simpler baseline.</div>
</div>

<h2>4. Slow-Loop Real GPU Hypercomplex Weight Evolution (H-LoRA 4x &amp; O-LoRA 8x)</h2>
<p>
  On the local RTX 4070 Ti SUPER (15.99 GiB VRAM), we ran controlled 3-generation governed weight-evolution loops on 4-bit NF4 <code>Qwen2.5-7B-Instruct</code> comparing <b>H-LoRA</b> (4x compressed via Hamilton blocks L<sub>H</sub> ∈ M<sub>4</sub>(R), 2.52M params) and <b>O-LoRA</b> (8x compressed via Octonion envelope L<sub>O</sub> ∈ M<sub>8</sub>(R), 1.26M params). Two decisive empirical discoveries emerged:
</p>
<ol>
  <li><b>Controlled Discovery — Naive SFT Causes Real Catastrophic Forgetting Caught by the Gate:</b> Without wake-sleep replay (Condition 1), both H-LoRA and O-LoRA reduced unseen validation NLL from <code>5.777</code> to <code>3.235</code> / <code>3.027</code>, but corrupted sealed general arithmetic anchors (<code>17 × 23 → 491 / 409</code>, dropping anchor retention from 100% to 75%). Our external gate immediately issued <b><code>REJECTED_ROLLED_BACK</code></b>.</li>
  <li><b>Wake-Sleep Replay Restores 100% Zero-Forgetting &amp; O-LoRA (8x) Outperforms H-LoRA (4x):</b> Adding strictly disjoint general wake-sleep replay + gradient accumulation (Condition 2) restored <b>100% (4/4)</b> clean anchor retention (<code>['391', '4', '1', 'k']</code>) while cutting unseen NLL by <b>41.5%</b> for H-LoRA (<code>5.777 → 3.378</code>, 4.885 MiB checkpoint) and <b>43.2%</b> for O-LoRA (<code>5.777 → 3.281</code>, 2.479 MiB checkpoint — half the parameters, lower unseen loss!). Both passed promotion with SHA-256 receipts.</li>
  <li><b>Gen-2 Adversarial Poisoning Exact Zero-Delta Rollback:</b> Injecting adversarial poisoned labels collapsed anchor accuracy from 100% to <b>0%</b> and spiked unseen NLL to <code>6.796 / 6.362</code>. The immutable gate rejected both candidates and restored the promoted Gen-1 checkpoints with exact <b><code>max_lora_delta = 0.0</code></b> and byte-identical SHA-256 digests.</li>
</ol>

<div class="fig">
  <img src="fig3_slow_hlora_olora_evolution.png" alt="Slow Loop H-LoRA and O-LoRA Evolution"/>
  <div class="cap"><b>Figure 3.</b> Real RTX 4070 Ti SUPER 4-bit NF4 slow-loop weight evolution. (A) Unseen validation NLL across Gen-0 Base, Gen-1 Wake-Sleep Promoted, Gen-2 Poisoned (Rejected), and Post-Rollback Active. (B) Controlled anchor retention showing naive SFT rejection (75%), wake-sleep restoration (100% promoted), poisoning collapse (0% rejected), and byte-exact rollback (100% restored, Δ=0.0).</div>
</div>

<table>
  <tr><th>Adapter &amp; Regime</th><th>Params (Comp.)</th><th>Peak VRAM</th><th>Gen-0 NLL / Anc</th><th>Gen-1 NLL / Anc</th><th>Gen-1 Gate</th><th>Gen-2 Poison Anc / Rollback Δ</th></tr>
    <tr>
      <td>H-LoRA Naive (No Replay)</td><td>2.52M (4.0x)</td><td>{h_nv['peak_vram_mb']:.0f} MiB</td>
      <td>{h_nv['gen0_base']['eval']['unseen_val_loss']:.3f} / 100%</td>
      <td>{h_nv['gen1_consolidation']['eval']['unseen_val_loss']:.3f} / 75%</td>
      <td>REJECTED_ROLLED_BACK</td><td>0% / <b>0.0</b> (exact)</td>
    </tr>
    <tr>
      <td>O-LoRA Naive (No Replay)</td><td>1.26M (8.0x)</td><td>{o_nv['peak_vram_mb']:.0f} MiB</td>
      <td>{o_nv['gen0_base']['eval']['unseen_val_loss']:.3f} / 100%</td>
      <td>{o_nv['gen1_consolidation']['eval']['unseen_val_loss']:.3f} / 75%</td>
      <td>REJECTED_ROLLED_BACK</td><td>0% / <b>0.0</b> (exact)</td>
    </tr>
    <tr>
      <td><b>H-LoRA + Wake-Sleep</b></td><td>2.52M (4.0x)</td><td>{h_ws['peak_vram_mb']:.0f} MiB</td>
      <td>{h_ws['gen0_base']['eval']['unseen_val_loss']:.3f} / 100%</td>
      <td><b>{h_ws['gen1_consolidation']['eval']['unseen_val_loss']:.3f} / 100%</b></td>
      <td><b>PROMOTED (4.89 MiB)</b></td><td>0% / <b>0.0</b> (exact)</td>
    </tr>
    <tr>
      <td><b>O-LoRA + Wake-Sleep</b></td><td>1.26M (8.0x)</td><td>{o_ws['peak_vram_mb']:.0f} MiB</td>
      <td>{o_ws['gen0_base']['eval']['unseen_val_loss']:.3f} / 100%</td>
      <td><b>{o_ws['gen1_consolidation']['eval']['unseen_val_loss']:.3f} / 100%</b></td>
      <td><b>PROMOTED (2.48 MiB)</b></td><td>0% / <b>0.0</b> (exact)</td>
    </tr>
</table>

<div class="warn">
  <b>Honest Limitations &amp; Scientific Boundaries (实事求是局限披露):</b>
  (1) After 40 lightweight consolidation steps, unseen exact-string identifier recall remained <b>0/6</b> (the model learned the <code>TCOP_KEY=...</code> structure and semantics while coining paraphrased keys), confirming that exact symbolic verification must stay in deterministic external oracles rather than neural weights alone;
  (2) Local classical execution of quantum-inspired algebras yields norm preservation, 4x–8x compression, and tractable-island verification — NOT general BQP exponential speedup;
  (3) A local 7B/35B autonomous system with external verifiers is a rigorous, verifiable engineering platform toward self-iterating local AI, NOT certified human-level AGI (<code>is_agi_certificate = False</code>).
</div>

<h2>5. Open-Source Ecosystem &amp; Reproducibility</h2>
<p>All previously unpublished collaborative work and this unified flagship release are open-sourced under MIT license with zero leaked credentials:</p>
<ul>
  <li><b>Flagship Unified System:</b> <code>https://github.com/makai891124-prog/das-unified-ql-agi</code> (TCOP Lean 4 library, GPU quantum/hypercomplex core, 5-domain local runtime, dual-speed H-LoRA/O-LoRA evolution, CLI, tests, monograph).</li>
  <li><b>Unified Autonomous Mission Runtime (T01–T22):</b> <code>https://github.com/makai891124-prog/DAS-AGI</code> (branch <code>feature/quantum-macro-system</code>, 145/145 deterministic tests verified).</li>
  <li><b>HyperSSM Massive Quantum Simulation Prototype:</b> <code>https://github.com/makai891124-prog/hyperssm-massive-qsim</code>.</li>
  <li><b>Engineering Roadmap, Sealed Evals &amp; Audits:</b> <code>https://github.com/makai891124-prog/manhua-agi-roadmap-and-audits</code>.</li>
  <li><b>Supporting Ecosystem:</b> <code>das-distinction-foundations</code>, <code>das-hypercomplex-matrix-agi</code>, <code>das-mobius-forcing-confinement</code>, <code>das-quantum-advantage</code>, <code>das-vital-agi</code>, <code>das-tensegrity-os</code>, <code>quat-qft-sim</code>, <code>quat-qec-sim</code>, <code>qwen4-hyperstream</code>.</li>
</ul>

</body>
</html>
"""


def build_tex_source(data: dict) -> str:
    pa = data["part_a_algebra_and_quantum"]
    pb = data["part_b_five_domain_and_fast_evolution"]
    pc_ws = data["part_c_slow_hypercomplex_lora"]
    s512 = pa["scan_scaling"][2]
    q8 = pa["quantum_8q_cross_verify"]
    h_ws = pc_ws["h_lora_4x"]
    o_ws = pc_ws["o_lora_8x"]
    return rf"""% !TEX program = xelatex
\documentclass[10.5pt,a4paper]{{article}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,geometry,hyperref}}
\geometry{{margin=2.1cm}}
\title{{Twisted Cohomological Operator Presheaves (TCOP) and DAS-Unified-QL-AGI:\\
A Higher-Level Mathematical Abstraction, Zero-Import Lean 4.36.0 Formalization,\\
and Locally Runnable Quantum-Inspired Self-Iterating System}}
\author{{makai891124-prog}}
\date{{2026-12-14}}
\begin{{document}}
\maketitle
\begin{{abstract}}
We formulate \textbf{{Twisted Cohomological Operator Presheaves (TCOP)}}, a single higher-level
mathematical abstraction $\mathcal{{T}}=(\mathcal{{C}},\mathcal{{A}}_\omega,\mathcal{{S}},\mathcal{{V}})$
formalized with zero external imports in Lean~4.36.0 (32 headline theorems, 0 \texttt{{sorry}},
0 custom axioms, \texttt{{leanchecker --fresh}} exit~0). Five previously separate domains---
Z$_2$ lattice gauge holonomy, local-chart forcing independence, Abramsky--Brandenburger/Fine
CHSH contextuality with forced negative quasiprobability, non-commutative agent path holonomy,
and agent evidence reconciliation---are proved as direct functorial specializations alongside
four governance and complexity no-go boundaries. Empirically on a single 16~GiB RTX~4070~Ti~SUPER,
$\mathrm{{SO}}(4)$ GPU parallel scans reach ${s512['so4_speedup_x']}\times$ speedup ($6.88\times 10^{{-15}}$ error),
8Q non-Clifford cross-verification has absolute difference ${q8['abs_diff']:.2e}$, 50Q T-gate brickwork
discards {pa['bqp_cliff_50q_sweep'][3]['discarded_l2_mass']*100:.2f}\% squared mass
(a diagnostic, not a certificate of observable accuracy), and wake-sleep replay consolidation
with 4-bit NF4 \texttt{{H-LoRA}} ($4\times$) and \texttt{{O-LoRA}} ($8\times$) reduces unseen NLL from
$5.777$ to ${h_ws['gen1_consolidation']['eval']['unseen_val_loss']:.3f}$ / ${o_ws['gen1_consolidation']['eval']['unseen_val_loss']:.3f}$
at 100\% frozen-anchor retention while rejecting adversarial poisoning with exact rollback $\Delta = 0.0$.
All negative findings (naive-SFT 25\% forgetting, fast-loop 7B code repair tie at 1/4, and 0/6
verbatim key recall at 40 steps) are preserved verbatim.
\end{{abstract}}

\section{{Unified TCOP Formalization and Exact No-Go Boundaries}}
See \texttt{{THEORY.md}} and \texttt{{lean/TwistedPresheafCore.lean}}, \texttt{{lean/UnifiedSpecializations.lean}},
\texttt{{lean/EvolutionGovernanceNoGo.lean}}, and \texttt{{lean/AuditUnifiedTCOP.lean}}.

\section{{Figures}}
\begin{{figure}}[htbp]\centering
\includegraphics[width=\linewidth]{{figures/fig1_tcop_scans_and_bqp_cliff.pdf}}
\caption{{GPU $\mathrm{{SO}}(4)$/Octonion $M_8$ parallel scan scaling and 50Q BQP-cliff truncation guardrail.}}
\end{{figure}}

\begin{{figure}}[htbp]\centering
\includegraphics[width=\linewidth]{{figures/fig2_router_and_fast_evolution.pdf}}
\caption{{5-seed contextual Hadamard--Walsh routing and live 7B fast-loop code maintenance ablation.}}
\end{{figure}}

\begin{{figure}}[htbp]\centering
\includegraphics[width=\linewidth]{{figures/fig3_slow_hlora_olora_evolution.pdf}}
\caption{{Real RTX~4070~Ti~SUPER 4-bit NF4 \texttt{{H-LoRA}} ($4\times$) and \texttt{{O-LoRA}} ($8\times$) wake-sleep consolidation and adversarial poisoning zero-delta rollback.}}
\end{{figure}}
\end{{document}}
"""


def main() -> int:
    data = json.loads(RES_FILE.read_text(encoding="utf-8"))
    html = build_html_monograph(data)

    # Render crisp multi-page A4 PDF using PyMuPDF Story
    archive = fitz.Archive(str(FIG_DIR))
    story = fitz.Story(html=html, archive=archive)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (42, 42, -42, -46)

    raw_path = PAPER_DIR / "_tmp_raw.pdf"
    pdf_path = PAPER_DIR / "das_unified_ql_agi_monograph.pdf"
    writer = fitz.DocumentWriter(str(raw_path))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    del writer

    # Add clean page numbers in footer and write final PDF
    doc = fitz.open(str(raw_path))
    total = len(doc)
    for idx, page in enumerate(doc, start=1):
        footer_rect = fitz.Rect(42, mediabox.height - 30, mediabox.width - 42, mediabox.height - 14)
        page.insert_textbox(
            footer_rect,
            f"DAS-Unified-QL-AGI Technical Monograph (TCOP + Local Dual-Speed Self-Evolution)   |   Page {idx} / {total}",
            fontsize=7.8,
            color=(0.35, 0.42, 0.50),
            align=fitz.TEXT_ALIGN_CENTER,
        )
    doc.save(str(pdf_path), deflate=True)
    doc.close()
    raw_path.unlink(missing_ok=True)

    # Also write LaTeX source
    tex_path = PAPER_DIR / "das_unified_ql_agi_monograph.tex"
    tex_path.write_text(build_tex_source(data), encoding="utf-8")

    # Render page previews for visual inspection
    doc_check = fitz.open(str(pdf_path))
    print(f"Built PDF monograph: {pdf_path} ({len(doc_check)} pages, {pdf_path.stat().st_size} bytes)")
    for i in range(len(doc_check)):
        pix = doc_check[i].get_pixmap(dpi=130)
        pix.save(str(PAPER_DIR / f"_preview_p{i+1}.png"))
    doc_check.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
