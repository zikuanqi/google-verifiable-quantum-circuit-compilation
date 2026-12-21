# -*- coding: utf-8 -*-
"""Renumber the report sections (## N. / ### N.M) and insert a new section 2.

Current: 2 = 背景与验证框架 (2.1-2.4)
New layout:
  1 概述
  2 比赛概况            <- new
  3 验证框架            (was 2)
  4 工程基础设施        (was 3)
  5 Benchmark I         (was 4)
  6 Benchmark II        (was 5)
  7 Benchmark III       (was 6)
  8 结果汇总与参考校准  (was 7)
  9 复现说明            (was 8)
  10 参考               (was 9)
"""
import re

PATH = "docs/wechat_article.md"
text = open(PATH, encoding="utf-8").read()

# 1) renumber from high to low: old N -> N+1 for every heading N >= 2
for n in range(9, 1, -1):
    text = re.sub(rf"^## {n}\. ", f"## {n + 1}. ", text, flags=re.M)
    for m in range(20, 0, -1):
        text = re.sub(rf"^### {n}\.{m} ", f"### {n + 1}.{m} ", text, flags=re.M)

# 2) rename the shifted section titles 2 -> 3 ("背景与验证框架" -> "验证框架")
text = text.replace("## 3. 背景与验证框架", "## 3. 验证框架")

NEW_SECTION = """## 2. 比赛概况

### 2.1 赛事信息

| 项目 | 内容 |
| :--- | :--- |
| 名称 | Google Quantum AI — Verifiable Quantum Circuit Compilation |
| 主办 | Google Quantum AI(Google LLC),平台为 Kaggle |
| 类型 | Featured 竞赛(算法型,非传统机器学习) |
| 创建 / 开放 | 2026-08-19 创建,2026-10-22 正式开放 |
| 截止时间 | 2027-01-20 23:59 UTC(新参赛者截止 2027-01-13) |
| 奖池 | 总额 $150,000 |
| 团队规模 | 最多 5 人;允许在截止前合并队伍 |
| 提交限制 | 每天 5 次;最终最多选择 2 份 Final Submission |
| 许可 | 获奖方案与数据均要求 Apache 2.0 |
| 参赛规模 | 截至本报告 60 支队伍上榜 |

赛事目标可以用一句话概括:**在固定的问题规模上,把三个真实量子算法中子程序的容错成本尽可能压
低,并用公开的经典验证器证明你的电路仍然算对。** 参赛者不需要量子物理背景,只需要会写电路、
会做数值优化——比赛官方的说法是 "reducing the resources required for quantum applications"。

### 2.2 三个基准

比赛固定三个 benchmark,每个都是一个"成本主导子程序"的孤立版本,问题规模固定、不可换题:

| 基准 | 背景应用 | 优化目标 | 关键规模参数 |
| :--- | :--- | :--- | :--- |
| **B1 · invsqrt** | 惯性约束核聚变模拟:粒子间库仑势 | 相位电路 \\|x⟩→e^{2πi/√x}\\\|x⟩ | x ≤ 3,133,452(22 位输入),容差 2⁻²⁴ |
| **B2 · DQI** | 解码量子干涉 / 最优多项式交(OPI) | Reed–Solomon 可逆伴随式译码器 | (m,n,b) = (4095, 70, 12),纠错半径 35 |
| **B3 · DFTHC** | 量子化学:固氮酶 FeMoCo 基态能量估计 | 张量分解 + QROM 查表 + Givens 旋转树 | N = 76 轨道,η = 113 电子 |

三个基准共享同一套 kickmix 电路模型与同一个验证思路(见第 3 章),但成本函数与失败预算不同:
B1 要求每个测试输入都通过,B2 允许少量失败并计入重复开销,B3 则把误差容限做成硬性接受门槛。

### 2.3 提交与评分规则

提交物是**单个 zip 压缩包**,内部固定结构:

```text
submission.zip
├── invsqrt.kmx  或  invsqrt.kmb      # Benchmark I 电路
├── dqi.kmx      或  dqi.kmb          # Benchmark II 电路
└── dfthcsos/
    ├── angle_k_0.km[xb] … angle_k_<K-1>.km[xb]   # Benchmark III 的 ANGLE 电路族
    └── submission.npz                             # 分解参数与 Givens 树
```

- 电路格式为 kickmix 文本(`.kmx`)或二进制(`.kmb`),两者等价;
- 评分时 Graders 用比赛数据里的验证器对每份提交逐 benchmark 模拟,约需 45 分钟;
- 同一份提交会在公开/私有两个 split 上各验证一次,每个 split 使用独立的私有盐值,
  因此同一份电路在两个 split 上的分数可能略有差异;
- 单项分数为「基线成本 / 提交成本」,总分是三项的几何平均,基线提交恰为 1.0。

### 2.4 奖项设置

| 奖项 | 金额 | 说明 |
| :--- | :--- | :--- |
| 第 1 名 | $50,000 | |
| 第 2 名 | $25,000 | |
| 第 3 名 | $10,000 | |
| 第 4–6 名 | 各 $5,000 | 合计 $15,000 |
| 里程碑奖(Mid-Competition Milestone) | $10,000 | 阶段性评审,需公开 notebook |
| 最长领先奖(Longest Leader) | $10,000 | 累计占据榜首时间最长 |
| 单项表现奖(Single Task Performance) | 合计 $30,000 | 三个基准各设奖项 |

此外比赛按 Kaggle Featured 竞赛惯例授予积分与奖牌。值得注意的是,**附加奖共 $50,000**,
其中两项(Task Performance 与 Milestone)要求公开方案或 notebook——这也是本报告与项目代码
选择开源归档的原因之一。

### 2.5 开放资料与本地验证

比赛官方把**验证器源码**(invsqrt / dqi / dfthcsos 三套)与 kickmix 运行时随数据一起下发,
本地即可完成与线上完全一致的打分:

| 资源 | 内容 | 用途 |
| :--- | :--- | :--- |
| `verifiers/` | 三个 benchmark 的官方验证脚本 | 本地复现评分、快速迭代 |
| `kickmix/` | kickmix.so(Python 扩展) | 电路构建与经典模拟 |
| `sample_submission/` | 三个基准的官方示例提交 | 校准基线 = 1.0 |
| `verifiable_circuit_compilation.pdf` | 比赛说明论文(arXiv:2610.23832) | 规格与验证策略的权威来源 |

官方同时发布了 metric 实现(competition metric notebook),其逻辑与本地验证器一致:每个 split
用自己的盐值跑三个验证器,再对「基线成本 / 实际成本」取几何平均。这一点让参赛者可以在本地
完全复现线上评分,也是本工作能够高频迭代的前提。

"""

# insert before the new "## 3. 验证框架"
anchor = "## 3. 验证框架"
assert anchor in text
text = text.replace(anchor, NEW_SECTION + anchor, 1)
open(PATH, "w", encoding="utf-8").write(text)
print("inserted section 2; chars:", len(text))
