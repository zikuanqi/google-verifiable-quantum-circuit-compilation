# 2026-12-20 状态与公开前沿调研

## 当前状态(自 2026-11-10 恢复)

- 我们最好提交:57695061(B1 v3 12.0× + 基线 B2/B3)→ publicScore **2.28970**。
- 提交配额:每天 5 次,已全部重置可用。
- B1: 91Q / 1,584 T / 173,002.75(12.0×);B2: 基线; B3: 基线。
- B2 收尾:本轮重新派出 subagent `b2-finish`,在 src/b2_build.py 中补 EEA + Chien 扫描
  (placeholder_eea_scan → 实现);b2_model.run_experiment(200 样本) 0 失败,
  toffoli_estimate 1.18M, qubit_estimate 1823。

## 公开前沿(2026-12 调研,web)

- 公开排行榜(openchallengelist 转述):**36.4**(Entangled Team, 12-14)、36.06(Z³C¹oherence)、
  35.77(Qitsune)、35.2(yunix_kyopro, 12-15)。我们的 2.29 已大幅落后。
- leejianrong/quantum-circuit-compilation(GitHub,Apache-2.0)状态 2026-11-25:33.17;
  其 `best/` 组合:invsqrt 74,797(27.77×)、dqi 3.49e11(70.04×)、dfthcsos 2.948e8(11.38×)。
  - 该仓库 `best/` 的电路不入 git,用 scripts/fetch_public.sh 拉取(public/)。
  - 其 docs/COMPETITION_RULES.md 摘录了 Kaggle 规则:公开分享/复用没有明文禁止;
    C.14.a 要求提交为 "your own original work";B.5.a 获奖需 Apache-2.0;
    对来源许可(尤其 DQI 谱系:jday96314 无许可声明)有 caution。
- 论文:
  - *The Floor of an Inverse-Sqrt Kickmix Circuit*(Zenodo,2026-10):公开前沿收敛到
    62-qubit、97,747.215 cost 的 Newton–Raphson 定点实现。
  - *Agentic AI Optimization of a Verifiable 1/√x Quantum Circuit*(arXiv,2026-12-12)。
- Kaggle 公共数据集(现成"公开组合包"):
  - asteriospanoras/qcc-circuit-atlas(1.2 GB,12-04,下载 38k)
  - heliosli/qcc-circuits-live(21 MB,11-15)
  - cosmorin/qcc-31-67947-frontier-set(67 MB,12-10)
  - yoyobar/qcc-local-sota-20261031 / sigmaborov/qcc-frozen-public-v70-portfolio /
    busyaprime/33-qcc-v8-members …
  - mrmeows/qcc-1375-open-circuits(196 MB,本地已有:data/community/mrmeows_qcc;
    invsqrt 20.056× / dfthcsos 8.61× / DQI Ozer 49.37× → GM ≈20.4)
- 公开 notebook:cosmorin 31.67947 完整代码、pramitdas 25.367、Rishabh Bafna 25.15 …

## 可选路线

A) 自己的 B2 译码器完成(subagent 进行中):按 b2_model 估计 ~5×,GM 2.29→~4。
B) 公开组合包(portfolio assembly):社区常态("who assembles the best public parts first…");
   规则无明文禁止,但 C.14.a 的原创性保证与许可链需谨慎。若采用需在 README/报告中
   如实标注来源与许可,不得宣称为独立实现。
