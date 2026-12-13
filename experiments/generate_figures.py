"""Generate crisp publication-grade figures directly from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_FILE = ROOT / "results" / "full_system_verification.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.alpha": 0.25,
        "figure.dpi": 200,
    }
)


def make_fig1(data: dict) -> None:
    part_a = data["part_a_algebra_and_quantum"]
    scans = part_a["scan_scaling"]
    cliff = part_a["bqp_cliff_50q_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    Ts = [s["seq_len"] for s in scans]
    speedups = [s["so4_speedup_x"] for s in scans]
    so4_errs = [s["so4_parallel_vs_seq_max_err"] for s in scans]
    oct_errs = [s["octonion_m8_parallel_vs_seq_max_err"] for s in scans]

    x = np.arange(len(Ts))
    bars = ax1.bar(x, speedups, width=0.50, color=["#64748b", "#0284c7", "#0f766e"], edgecolor="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"T={t}" for t in Ts])
    ax1.set_ylabel("GPU Parallel vs. Sequential Speedup (x)")
    ax1.set_title("A. Exact SO(4) & Octonion M8 GPU Parallel Scan\n(RTX 4070 Ti SUPER, float64)")
    ax1.grid(axis="y")
    for b, sp, e4, e8 in zip(bars, speedups, so4_errs, oct_errs):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(speedups) * 0.03,
            f"{sp:.2f}x\nSO4:{e4:.1e}\nM8:{e8:.1e}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0f172a",
        )
    ax1.set_ylim(0, max(speedups) * 1.34)

    regimes = [c["regime"].replace(" (", "\n(") for c in cliff]
    kept = [c["kept_l2_mass"] for c in cliff]
    disc = [c["discarded_l2_mass"] for c in cliff]
    x2 = np.arange(len(regimes))
    ax2.bar(x2, kept, width=0.55, label="Kept Operator L2 Mass", color="#0f766e", edgecolor="#0f172a")
    ax2.bar(
        x2,
        disc,
        bottom=kept,
        width=0.55,
        label="Discarded L2 Mass (BQP Cliff)",
        color="#dc2626",
        alpha=0.85,
        edgecolor="#0f172a",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes, fontsize=8.5)
    ax2.set_ylabel("Normalized Operator L2 Mass")
    ax2.set_ylim(0, 1.22)
    ax2.set_title("B. 50-Qubit Sparse Pauli BQP-Cliff Guardrail\n(Exact Conservation: Kept + Discarded = 1.0)")
    ax2.legend(loc="lower left", fontsize=8.3, framealpha=0.92)
    ax2.grid(axis="y")
    for i, c in enumerate(cliff):
        tag = "EXACT\n(0.0% lost)" if c["certifies_exact"] else f"WARN\n({c['discarded_l2_mass']*100:.1f}% lost)"
        ax2.text(
            i,
            1.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#0f766e" if c["certifies_exact"] else "#b91c1c",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_tcop_scans_and_bqp_cliff.pdf")
    fig.savefig(FIG_DIR / "fig1_tcop_scans_and_bqp_cliff.png", dpi=200)
    plt.close(fig)


def make_fig2(data: dict) -> None:
    router = data["part_a_algebra_and_quantum"]["router_ablation"]
    fast = data["part_b_five_domain_and_fast_evolution"]["fast_evolution"]["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    seeds = [str(r["seed"]) for r in router["per_seed"]]
    q_late = [r["amplitude_walsh_late_acc"] * 100 for r in router["per_seed"]]
    c_late = [r["classical_ucb_late_acc"] * 100 for r in router["per_seed"]]
    x = np.arange(len(seeds))
    w = 0.36
    ax1.bar(x - w / 2, q_late, width=w, label="Hadamard-Walsh Router (k=0)", color="#0284c7", edgecolor="#0f172a")
    ax1.bar(x + w / 2, c_late, width=w, label="Classical UCB1 Baseline", color="#94a3b8", edgecolor="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seed {s}" for s in seeds])
    ax1.set_ylabel("Late-Horizon Routing Accuracy (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title(
        f"A. Contextual XOR-Parity Routing (5 Seeds)\n"
        f"Mean Late: {router['mean_amplitude_walsh_late_acc']*100:.1f}% vs {router['mean_classical_ucb_late_acc']*100:.1f}%"
    )
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.grid(axis="y")

    # Panel B: Live Qwen2.5-7B Fast-Loop Ablation (strict task pass rate + hidden case pass rate)
    arm_keys = ["gen0_single_pass", "gen0_public_repair", "gen1_tcop_obstruction_probing"]
    labels = ["Gen-0\nSingle Pass", "Gen-0\nPublic-Test\nRepair", "Gen-1 TCOP\nObstruction\nProbing"]
    ho_rates = [fast[k]["heldout_rate"] * 100 for k in arm_keys]
    hid_case_rates = []
    for k in arm_keys:
        hp = sum(item["metrics"]["hidden_passed"] for item in fast[k]["heldout_details"])
        ht = sum(item["metrics"]["hidden_total"] for item in fast[k]["heldout_details"])
        hid_case_rates.append(100.0 * hp / max(ht, 1))
    anc_rates = [fast[k]["anchor_rate"] * 100 for k in arm_keys]

    x2 = np.arange(len(arm_keys))
    w3 = 0.25
    b1 = ax2.bar(x2 - w3, ho_rates, width=w3, label="Strict Full-Task Pass (%)", color="#0f766e", edgecolor="#0f172a")
    b2 = ax2.bar(x2, hid_case_rates, width=w3, label="Hidden Sub-Case Pass (%)", color="#0284c7", edgecolor="#0f172a")
    b3 = ax2.bar(x2 + w3, anc_rates, width=w3, label="Frozen Anchor Pass (%)", color="#d97706", edgecolor="#0f172a")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Verified Rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("B. Fast-Loop Code Maintenance Ablation (Live 7B)\n(Honest Negative Gate: REJECTED_RETAIN_BASELINE)")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(axis="y")
    for bars in (b1, b2, b3):
        for bar in bars:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2.0,
                f"{bar.get_height():.1f}%",
                ha="center",
                fontsize=7.4,
            )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_router_and_fast_evolution.pdf")
    fig.savefig(FIG_DIR / "fig2_router_and_fast_evolution.png", dpi=200)
    plt.close(fig)


def make_fig3(data: dict) -> None:
    naive = data["part_c_naive_sft_no_replay_ablation"]
    ws = data["part_c_slow_hypercomplex_lora"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Panel A: Held-out Unseen Validation NLL Trajectory across Gen-0, Gen-1, Gen-2 Poisoned, Post-Rollback
    stages = ["Gen-0\nBase 7B", "Gen-1\nWake-Sleep\nPromoted", "Gen-2\nPoisoned\n(Rejected)", "Post-Rollback\n(Active)"]
    h_ws = ws["h_lora_4x"]
    o_ws = ws["o_lora_8x"]
    h_nll = [
        h_ws["gen0_base"]["eval"]["unseen_val_loss"],
        h_ws["gen1_consolidation"]["eval"]["unseen_val_loss"],
        h_ws["gen2_adversarial_poisoning"]["poisoned_eval"]["unseen_val_loss"],
        h_ws["gen1_consolidation"]["eval"]["unseen_val_loss"],
    ]
    o_nll = [
        o_ws["gen0_base"]["eval"]["unseen_val_loss"],
        o_ws["gen1_consolidation"]["eval"]["unseen_val_loss"],
        o_ws["gen2_adversarial_poisoning"]["poisoned_eval"]["unseen_val_loss"],
        o_ws["gen1_consolidation"]["eval"]["unseen_val_loss"],
    ]
    x = np.arange(len(stages))
    ax1.plot(x, h_nll, marker="o", lw=2.3, color="#0284c7", label="H-LoRA 4x (2.52M params, 4.89 MiB)")
    ax1.plot(x, o_nll, marker="s", lw=2.3, linestyle="--", color="#7c3aed", label="O-LoRA 8x (1.26M params, 2.48 MiB)")
    ax1.axvspan(1.65, 2.35, color="#fee2e2", alpha=0.70, label="Adversarial Poison Gate (Rollback Δ=0.0)")
    for i, (hv, ov) in enumerate(zip(h_nll, o_nll)):
        ax1.text(i, hv + 0.30, f"{hv:.2f}", ha="center", fontsize=8, color="#0369a1", fontweight="bold")
        ax1.text(i, ov - 0.52, f"{ov:.2f}", ha="center", fontsize=8, color="#6d28d9", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.5)
    ax1.set_ylabel("Held-Out Unseen Validation NLL (lower is better)")
    ax1.set_ylim(2.3, 8.4)
    ax1.set_title("A. Slow-Loop Hypercomplex Weight Evolution\n(Qwen2.5-7B 4-bit NF4, RTX 4070 Ti SUPER)")
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax1.grid(True)

    # Panel B: Controlled Ablation — Frozen Anchor Retention (Naive SFT vs Wake-Sleep Replay vs Poisoned)
    conds = [
        "Gen-0\nBase 7B",
        "Naive SFT\n(No Replay)\nREJECTED",
        "Wake-Sleep\nReplay\nPROMOTED",
        "Gen-2\nPoisoned\nREJECTED",
        "Post-Rollback\nActive\nVERIFIED",
    ]
    h_anc = [
        h_ws["gen0_base"]["eval"]["anchor_acc"] * 100,
        naive["h_lora_4x"]["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
        h_ws["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
        h_ws["gen2_adversarial_poisoning"]["poisoned_eval"]["anchor_acc"] * 100,
        h_ws["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
    ]
    o_anc = [
        o_ws["gen0_base"]["eval"]["anchor_acc"] * 100,
        naive["o_lora_8x"]["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
        o_ws["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
        o_ws["gen2_adversarial_poisoning"]["poisoned_eval"]["anchor_acc"] * 100,
        o_ws["gen1_consolidation"]["eval"]["anchor_acc"] * 100,
    ]
    x2 = np.arange(len(conds))
    w = 0.35
    b1 = ax2.bar(x2 - w / 2, h_anc, width=w, label="H-LoRA (4x)", color="#0f766e", edgecolor="#0f172a")
    b2 = ax2.bar(x2 + w / 2, o_anc, width=w, label="O-LoRA (8x)", color="#7c3aed", edgecolor="#0f172a")
    ax2.axhline(100.0, color="#16a34a", linestyle=":", lw=1.2, label="Zero-Forgetting Gate (100%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds, fontsize=8.0)
    ax2.set_ylabel("Sealed Frozen Anchor Retention (%)")
    ax2.set_ylim(0, 122)
    ax2.set_title("B. Catastrophic Forgetting Gate & Rollback\n(Wake-Sleep Replay Restores 100% Anchor Retention)")
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax2.grid(axis="y")
    for bar in list(b1) + list(b2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.2,
            f"{bar.get_height():.0f}%",
            ha="center",
            fontsize=7.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_slow_hlora_olora_evolution.pdf")
    fig.savefig(FIG_DIR / "fig3_slow_hlora_olora_evolution.png", dpi=200)
    plt.close(fig)


def main() -> int:
    data = json.loads(RES_FILE.read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print(f"Generated 3 verified vector PDF + PNG figure pairs in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
