# 从 Pauli 截断计数到可验证的观测误差

2026-12-16 · [das-unified-ql-agi 审计基线 1d0dc0fd07](https://github.com/makai891124-prog/das-unified-ql-agi/tree/1d0dc0fd07e265e4be579ceef65ea5d1442bfc38) · [复核程序](check.py) · [跨项目总报告](https://github.com/makai891124-prog/manhua-agi-roadmap-and-audits/blob/main/research/math-audit-2026-12-16/INDEX.md)

**裁决**　整数门禁定理成立于给定前提。实现把小的累计平方质量称为 `certifies_exact`，可在可解析的单比特例子上产生接近 1 的观测误差。最有研究价值的是为每个观测量提供可计算的后验误差区间。

## 证据与反例

`lean/EvolutionGovernanceNoGo.lean:142–165` 证明若自然数满足 kept + discarded = total 且 kept + tol < total，则 discarded > tol。二审质询同一质量在不同观测方向是否有相同效果。例取被丢算子 $\epsilon X$ 或 $\epsilon Z$，两者平方质量均为 $\epsilon^2$，在零态上偏差分别为 0 和 $\epsilon$。此引理没有编码量子复杂性类下界、浮点误差或可观察量误差。

`das_ql_agi/quantum_core/quantum_compute.py` 中 `SparsePauliPropagator.propagate_z_expectation` 的 `_add` 在累加前后按幅值剪枝，仅在排序截尾阶段（约 263–281 行）累计系数平方。`check.py` 直接调用该类和独立态矢模拟器。对零态重复 $N$ 次 $R_x(\theta)$，真值 $\cos(N\theta)$。设 $0<\theta<\pi/4$，每步仅保留最大一项，归纳得到保留算子 $\cos^N(\theta) Z$，所以

$$ D=\sum_{j=0}^{N-1}\sin^2\theta\cos^{2j}\theta=1-\cos^{2N}\theta. $$

令 $\theta=c/N$，则 $D\sim c^2/N\to0$，但偏差趋于 $1-\cos c$，在 $c=\pi$ 时趋近 2。即使所有截断都正确记账，也无法给仅依赖 D 且在零连续趋零的统一误差上界。机制是多次小旋转可相干积累。

|N，角度|项上限，幅值阈，质量容差|记录 D|绝对偏差|精确标志|
|---|---|---:|---:|---|
|1，0.2|1，0，0|0.039470|约 0|否|
|2，0.005|1，默认，默认|0.000050|0.000025|是|
|100，π/200|1，0，0.025|0.024373|0.987738|是|
|100，π/200|100，0.016，0|0|0.987738|是|

最后一行单独暴露未计的阈值剪枝，阈值是刻意设置的压力条件。表格针对传播器的布尔值，`cross_verify_circuit` 另有可用时的态矢对照，可能拦下差异。没有据此判定历史大规模任务中的偏差数值。

## 可落地的界

把每一步近似传播写作 $\tilde O_j=U_j^\dagger\tilde O_{j-1}U_j-R_j$，用同一输入的**完整本步结果**与实际输出的差定义残差。幺正共轭保持算子范数。对任意密度矩阵，望远镜求和、三角不等式及 Pauli 串的单位算子范数给出

$$ |\Delta|\le\sum_j\|R_j\|_\infty\le\sum_j\|r_j\|_1\le \sqrt{(\sum_j m_j)(\sum_j\|r_j\|_2^2)}.$$

$r_j$ 是合并同类项后的残差系数，$m_j$ 是非零个数。若每步仅丢一个系数，则界为 $\sqrt{ND}$。对 $c$ 固定的旋转族，偏差与 $\sqrt{ND}$ 之比趋于 $(1-\cos c)/|c|$，说明一般不能把这里的 $\sqrt N$ 换成更低阶。对该族逐层一范数上界实测 1.56118。可再与归一化观测的已知区间相交。实际浮点执行另加舍入预算。

**实施顺序**　先合并再裁剪，分别记录阈值、容量、舍入误差。若为节省内存必须提前剪枝，按事件累计丢弃幅值的绝对值作为保守预算。拆成无截断、满足误差预算、超预算三种报告。以旋转族、Clifford 精确电路和小规模随机电路检查区间覆盖，再比较不同可观测量下区间宽度与峰值项数。`sheaf_obstruction.py` 的 CHSH 负质量界在确定性顶点取值为 ±2、带符号权重和为 1 时由 $|S|\le2(1+2N_-)$ 得到，不能代替上述模拟误差界。

可对照 [Characterizing Pauli propagation via operator complexity](https://www.nature.com/articles/s42005-026-02789-z) 对算子复杂度与截断的研究，以及 [Sparse Weyl Propagation](https://arxiv.org/abs/2611.41410) 的高维推广。这里给出特定实现的反例和后验界，未比较首创性。复核需 NumPy。

**补充的端到端检查**　保持 `cross_verify_circuit` 默认 tol 为 $10^{-10}$，设 19 比特（18 个旁观者）、项上限 1，对第 0 位做 10000 次 $R_x(9\cdot10^{-8})$。态矢对照未启用，程序返回 `passed=True`。记录 D 约 $8.10\cdot10^{-11}$，与解析解偏差 $4.05\cdot10^{-7}$。这说明若把同一个 tol 用作观测值容差，调用方仍有误判风险。此例调小了项上限。

## 复核入口

在仓库根目录，使用 Python 3.10 运行 `python -B research/math-audit-2026-12-16/check.py`。
