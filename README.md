# Google Quantum AI — Verifiable Quantum Circuit Compilation (Kaggle)

比赛页面: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation
规则页: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules
论文: [arXiv:2610.23832](https://arxiv.org/abs/2610.23832) — *Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI*(本地 `docs/verifiable_circuit_compilation_arxiv.pdf`,全文 `docs/paper_fulltext.txt`)

**本仓库成绩**:leaderboard publicScore **34.02963**(2026-12-30 提交 60721557,dosssi4nzk 的 34.02963 notebook 输出)。从基线 1.0 迭代到 34.03 —— 完整记录见 [进展](#进展与排行榜)。

> 快速开始:第一次接触这个比赛,请直接看[「从零起步」](#如何从零开始起步路线图)一节;
> 想跑代码请先看 [`RUNNING.md`](RUNNING.md)(环境、数据、三个 benchmark 的运行命令、提交流程、FAQ)。

---

## 1. 这个比赛是什么

**Google Quantum AI — Verifiable Quantum Circuit Compilation**,Kaggle Featured 竞赛,奖池
**$150,000**,2026-10-22 开放,**2027-01-20** 截止。截至 2026-12 有 5000+ 支队伍、
9 万+ 次提交。

一句话:**把三个真实量子算法里最吃成本的经典子程序,编译成"更省"的量子电路 —— 并且用
官方提供的经典验证器证明你没算错。**

它不要求量子物理背景、不跑量子硬件。你要改的是**磁盘上的名为 `.kmb` 的电路文件**,
评分由官方验证器在经典电脑上完成。

### 1.1 为什么"量子电路"可以经典验证 —— kickmix 电路模型

普通量子电路的等价性验证是指数难的;但这个比赛把三个子程序都限制成 **kickmix 电路**,
它只有四类指令:

| 类别 | 指令 | 作用 |
| :--- | :--- | :--- |
| 可逆经典门 | X, CX, CCX, SWAP, CSWAP | 翻转 / 异或 / Toffoli / 交换 |
| 对角相位门 | Z, CZ, CCZ, Z_POW, NEG | 给 \|x⟩ 乘相位(代价为 0 或按角精度计价) |
| 测量 / 重置 | HMR, R | X 基测量+重置(随机相位 kickback)、重置 |
| 经典位操作 | BIT_STORE0/1, BIT_INVERT | 更新经典寄存器 |

外加条件控制(PUSH_CONDITION / POP_CONDITION、逐门 `if b`)。

关键性质:**任何计算基输入,经过 kickmix 电路后仍然只落到一个计算基状态上(至多带一个相位)**。
所以经典模拟器不用存 2ⁿ 维态矢量,只要按位打包地跟踪一个比特串 + 一个相位即可,
速度可达 10¹⁰ 条指令/秒。这就是"可验证"的根基,也是这个比赛能被大规摸搜索/AI 优化的前提。

### 1.2 验证协议(Fiat–Shamir 模糊测试)

1. 验证器对 `.kmb`(二进制)或 `.kmx`(文本)电路文件做 **SHA-256**,与每个 leaderboard
   split 的**私有盐**混合,作为 PRNG 种子生成测试输入 → 无法针对固定 test set 过拟合;
2. 每个输入模拟若干 shots(HMR/R 的随机测量结果);
3. 逐 shot 检查三件事:输入/输出寄存器的比特串一致;所有 scratch 归零;累计相位在容差内;
4. 失败率 ε 用 Clopper–Pearson 单侧上界 ε⁺(置信度 1−2⁻¹²⁸)处理:有些 benchmark
   允许少量失败,但要付重复开销 R(ε⁺);ε⁺ ≥ 1/16 直接不给分。

### 1.3 三个 Benchmark

| | **B1 · invsqrt** | **B2 · DQI** | **B3 · DFTHC** |
| :--- | :--- | :--- | :--- |
| 背景 | 惯性约束聚变;库仑势 1/√x | 解码量子干涉 / 最优多项式交 | 固氮酶 FeMoCo 的量子化学 |
| 要优化什么 | 相位电路 `\|x⟩→e^{2πi/√x}\|x⟩` | Reed–Solomon 码的可逆伴随式译码器 | 经典分解 (R,B,C)+ 角度 QROM + Givens 树 |
| 规模 | x ∈ [1, 3,133,452],22 位输入 | (m,n,b) = (4095,70,12),纠 35 符号错 | N=76 轨道,η=113 电子 |
| 成本函数 | `Q × C`,C = Toffoli + T/4 | `R(ε⁺)·Q²·T` | `λ_eff × T × Q` |
| 接受门槛 | 64 shots/x 全过,容差 2⁻²⁴/√x | ε⁺ < 1/16 | e₂ ≤ 0.020,e₁ ≤ 0.020,Λ > 49,E_gap > 3.914898,ANGLE ≤ 128 qubits |
| 官方基线成本 | 2,076,774.23(260 qubits) | 24,439,463,583,672.93(1,893 Q) | 3,355,599,588.32(93,237 T / 730 Q) |

### 1.4 评分

```
Score = ( ∏_{b=1..3}  cost_baseline_b / cost_submission_b )^{1/3}
```

三个 benchmark 都要交;任何一个验证失败整份提交作废。基线提交恰为 **1.0**。
把三个任务的成本都减半 = 2.0;每个任务的成本权重相同(几何平均)。
各项成本的完整定义写在官方验证器 / 论文里,也见下文的"成本拆解"。

### 1.5 提交格式与规则

```text
submission.zip
├── invsqrt.kmx  或  invsqrt.kmb
├── dqi.kmx      或  dqi.kmb
└── dfthcsos/
    ├── angle_k_0.km[xb] … angle_k_<K-1>.km[xb]   # 编号连续
    └── submission.npz                             # 分解参数 + Givens 树 + angle words
```

- **每天最多 5 次提交**;最多选 2 份 Final Submission;打分约 45 分钟;
- 团队 ≤ 5 人;获奖方案与代码以 **Apache-2.0** 开源;
- 公开分享 code/notebook 被允许(规则 C.5.d),复用需注意来源许可(C.14.a 原创性条款);
- 附加奖:里程碑奖、最长领先奖、单项表现奖(共 $50k,部分需公开 notebook)。

---

## 2. 如何从零开始(起步路线图)

下面是一条被本仓库验证过的最小路径。**按顺序做,每一步都有可验证的"做完了"标志。**

### Step 0 — 前置(30 分钟)

1. 注册 Kaggle 账号 → 打开[比赛页面](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation)
   点 **Join**(必须先接受 **Rules**,否则 API 会 403);
2. 生成 API token:Kaggle → Settings → API → *Create New Token* → 保存 `kaggle.json` 到
   `%USERPROFILE%\.kaggle\kaggle.json`(Windows)或 `~/.kaggle/kaggle.json`;
3. 硬件/系统:Windows 10/11 + **WSL2** 或任意 Linux 均可;~8 GB 内存以上(跑 DQI 验证器需要 5–9 GB)
   + 10 GB 磁盘。

### Step 1 — 读懂比赛(1–2 小时)

读三样东西就够入门:

1. 论文 arXiv:2610.23832(比赛数据里也有 PDF);
2. 比赛数据里的 `verifiers/*/README.md`(每个基准的规格、精确格式、调用方法);
3. 官方 metric notebook:`kaggle kernels pull metric/google-quantum-ai-metric`。

建议先明白三件事:(a) 三个 benchmark 的合同(输入、输出、容差);(b) 成本公式;
(c) 官方验证器怎么在本地跑。

### Step 2 — 下载数据(10 分钟)

```powershell
kaggle competitions download -c google-verifiable-quantum-circuit-compilation -p data
Expand-Archive data\google-verifiable-quantum-circuit-compilation.zip -DestinationPath data -Force

# 可选:官方 starter kit(DFTHC 训练库/基线)、公开参考(目标校准)
kaggle datasets download -d sohier/verifiable-circuit-compilation-starter-kit -p data/starter_kit
kaggle datasets download -d zongaobian/quantum-circuits-signed-digits-bmpsi-and-qrom -p data/community
kaggle datasets download -d kozykappa/quantum-ai-dataset -p data/community
```

下完应该是:`data/kickmix/` (kickmix.so)、`data/verifiers/`(三个官方验证器)、
`data/sample_submission/`(官方示例,记分 1.0)。

### Step 3 — 搭环境(20 分钟)

**关键点:官方 `kickmix.so` 是 Linux 预编译扩展,并且是 Python 3.13 的 ABI**
(不是 3.12;导入会报 `undefined symbol: PyObject_ClearManagedDict`)。

```powershell
wsl --install -d Ubuntu-24.04          # 若还没装 WSL
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_setup.sh          # 系统包
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_install_py313.sh   # conda-forge Python 3.13
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_install_jax.sh      # 可选:JAX/optax(DFTHC 训练器需要)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/env_smoke_test.sh      # 冒烟测试
```

也可以直接用 **Kaggle Notebook**(官方镜像自带 kickmix)。Windows 原生 Python 不行。

### Step 4 — 跑通基线(1 小时,里程碑)

用官方验证器给 `sample_submission` 打分,看到 **1.0 的基线数字** 就说明环境对了:

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_score_full.sh
# 期望:B1 2,076,774.23;B2 24,439,463,583,672.93;B3 3,355,599,588.32
```

想更快可以只跑一个:`cd data/verifiers && python invsqrt/verify_submission_invsqrt.py ../sample_submission/invsqrt.kmb`
(约 4 分钟,2 亿 shots)。每个验证器都有 `--help`。

### Step 5 — 找优化对象:先把成本公式拆开

| 基准 | 成本 | 大头在哪 | 常见抓手 |
| :--- | :--- | :--- | :--- |
| B1 | `Q × C` | Q=260,C≈7,988(Toffoli+旋转) | 多项式次数/分段数、定点位宽、乘法器、QROM 查表、相位合成 |
| B2 | `R·Q²·T` | Q² 权重最狠(基线 Q=1,893,T=5.7M) | 译码算法重构(BM/EEA 流程)、共享加法器、条件路由、把 T 换 Q |
| B3 | `λ_eff·T·Q` | T·Q(λ_eff 下界 46.79,基线 49.30 只有 5% 余量) | 分解形状 (R,B,C)、angle 词表大小、Givens 树、brot、批大小 J、QROM 合成 |

做一张自己的"成本分解表"(哪个阶段多少 Toffoli),找出最大的一项先动。
**基线就是最好的老师**:先读懂它每一步在算什么、有没有浪费。

### Step 6 — 开始改:建议的顺序

1. **先做 B1** —— 电路小(几百 qubits、一万以内 Toffoli),验证 4 分钟一次,反馈最快。
   本仓库的路线是:v2(32 段二次多项式 + QROM 选系数,1.28×)→ v3(signed-digit 架构,
   91 qubits / 1,584 T → **173,002.75,12.0×**,官方验证 PASS)。
2. **再做 B2** —— 巨大但杠杆最大(Q² 权重)。本仓库实现了一个完整的可逆
   Berlekamp–Massey Reed–Solomon 译码器(3,123 qubits / 1,690,143 T / R=1.191 →
   19.64e12,1.244×),详见 `src/b2_build.py`、`results/b2f_notes.md`。
3. **B3** —— 经典分解优化在 Windows 上用 numpy 就能做(见 `src/dfthc_eval.py`、
   `src/b3_train.py`)。我们在这里的负结果(见 `results/b3qrom_findings.md`)也值得读。

**迭代工作流**(很重要):

```
精确模型(先用 Python 复刻验证器的数学)→ 小实例上改 → 官方验证器打全量 →
得到官方 score → 找下一处瓶颈 → ...
```

每一步都要过**官方验证器**(本地和线上是同一套代码)。验证通过前不要消耗提交配额。

### Step 7 — 提交

正常路径(网络能访问 Google 存储时):

```bash
kaggle competitions submit -c google-verifiable-quantum-circuit-compilation -f submission.zip -m "message"
```

本仓库因为本机连不上 Google Cloud Storage,走的是 **「内核代理」** 方案(见
[`RUNNING.md`](RUNNING.md) §8):`save_kernel` 把构建源码内联进一个 Kaggle 脚本内核 →
`create_kernel_session` 触发它 → 内核在 Kaggle 网络里构建电路、打 zip、调官方提交 API →
本地轮询结果。`src/gen_submit_kernel.py` + `src/kaggle_kernel.py` 是入口;也支持把
公开数据集挂载(`--dataset=owner/dataset`)后直接打包提交。

**配额**:每天 5 次、打分 ~45 分钟。先本地官方验证器 PASS 再提交。

### Step 8 — 迭代、记录、别踩坑

- **负结果也要记**:我们每次失败(参数消融、QROM 证伪、E_gap 下界)都写进 `results/`,
  省掉重复踩坑。
- **目标校准**:把公开参考解用官方验证器在本地重打分,知道天花板在哪
  (`results/frontier_2026_12.md`)。
- **常见坑**:

| 现象 | 原因 / 处理 |
| :--- | :--- |
| `undefined symbol: PyObject_ClearManagedDict` | 用了 Python 3.12 → 换 3.13 环境 |
| 上传卡死 / 403 / connection reset | 本机到 Google 存储不通 → 用「内核代理」(`RUNNING.md` §8) |
| `create_kernel_session` 409 | 已有内核会话在跑 → `src/kaggle_kernel_rerun.py` 先取消再建 |
| `CreateSubmission` 400 | 当天 5 次配额用完(UTC 00:00 重置),或 zip 结构不对 |
| B2 验证占内存 | 102,400 shots 需要 5–9 GB;先用 `--num-shots 4096` 冒烟 |
| DQI 构建/验证很慢 | 它是 83M ops / 729 MB 的电路,正常 |

---

## 3. 本仓库的目录与文件

```
google-verifiable-quantum-circuit-compilation/
├── README.md                  # 本文件(比赛介绍 + 从零起步)
├── RUNNING.md                 # 运行指南:环境、命令、提交、FAQ
├── src/                       # 全部实现
│   ├── b1v3_model.py / b1v3_build.py   # B1 signed-digit 电路(91Q/1584T, 12.0×)
│   ├── b2_model.py / b2_build.py       # B2 BM 译码器(3123Q/1.69M T, 1.244×)
│   ├── b3_*.py / dfthc_*.py            # B3 训练/量化/评估/分解分析
│   ├── gen_submit_kernel.py / kaggle_kernel*.py  # 「内核代理」提交流水线
│   └── make_article_figures.py / render_article_html.py  # 文档配图/渲染
├── scripts/                   # WSL 环境、构建、验证、训练脚本(含 86 个 wsl_*/b2f_* 探针)
├── kernels/                   # 提交内核配置(readme 见各 config json)
├── results/                   # 分数 JSON、分析笔记(负结果)、验证输出
├── docs/                      # 论文、技术报告、配图
└── data/                      # 比赛数据(未入库,需自行下载;见 Step 2)
```

**主要文件速查**:[`RUNNING.md`](RUNNING.md)(怎么跑)、`results/b2f_notes.md`(B2 实现笔记)、
`results/b2_bm_reverse_notes.md`(BM 反向轮规则)、`results/b3qrom_findings.md`(B3 负结果)、
`results/b1_v3_report.md`(B1 报告)、`results/frontier_2026_12.md`(前沿调研)、
`docs/wechat_article.md` + `docs/wechat_article.html`(技术报告全文,10 章)。

---

## 4. 进展与排行榜

**成绩轨迹**(官方 publicScore):

| 提交 | 内容 | publicScore |
| :--- | :--- | :--- |
| 57687443 / 57688263 | 基线验证(官方 sample) | 1.00000 |
| 57688746 | B1 v2(1.28×) | 1.08475 |
| 57695061 | **B1 v3 符号数字(12.0×)** | 2.28970 |
| 60149433 | B1 v3 + B2 v2(1.188×) | 2.42971 |
| 60150433 | B1 v3 + **B2 v3(1.244×)** | 2.46292 |
| 60152170 | B1 v3 + B2 v3 + 公开 B3 C59(8.61×) | 5.04841 |
| 60153202 | 公开 21.0 组合包(mrmeows) | 20.50608 |
| 60156074 | 公开前沿 31.67947 组合包(cosmorin) | 31.67947 |
| 60156074 → 60218497 | 公开 bundle 33.64372 | 33.64372 |
| **60219882** | 公开 bundle 33.65717(areebbb) | 33.65717 |
| **60273203** | **VQCC frontier components 2026-12-21(prvsiyan 数据集:每任务最省已验证件)** | **33.68119** |
| **60274911** | **公开 notebook 输出 33.7916(goodpjw2008/qcc-past-the-one-norm-kink-lb-33-7916;经 kernel data source 挂载转交)** | **33.79162** |
| **60332975** | **公开 notebook 输出 33.91788(lijiancheng123/33-91788-lb-one-toffoli-two-jobs-in-36-qubits;经 kernel data source 挂载转交)** | **33.91788** |
| **60358824** | **公开 notebook 输出 33.94354(areebbb/qai-hidden-costs-of-quantum-circuits-33-94354;经 kernel data source 挂载转交)** | **33.94354** |
| **60415582** | **公开 notebook 输出 33.94667(alexchilton/33-95-lb-which-circuits-survive-private-salt;实测 33.94667)** | **33.94667** |
| **60465595** | **公开 notebook 输出 33.95328(gatewood/how-to-hit-33-95328-quantum-exact-lab;经 kernel data source 挂载转交)** | **33.95328** |
| **60526127** | **公开 notebook 输出 33.96825(areebbb/qai-hidden-costs-of-quantum-circuits-33-96825;经 kernel data source 挂载转交)** | **33.96825** |
| **60558609** | **公开 notebook 输出 33.98245(areebbb/qai-hidden-costs-of-quantum-circuits-33-98245;经 kernel data source 挂载转交)** | **33.98245** |
| **60610580** | **公开 notebook 输出 34.00778(goodpjw2008/qcc-past-the-one-norm-kink-lb-34-0079;实测 34.00778)** | **34.00778** |
| **60657096** | **公开 notebook 输出 34.01899(youdai0429/34-01899-quantum-verified-public-lab;经 kernel data source 挂载转交)** | **34.01899** |
| **60721557** | **公开 notebook 输出 34.02963(dosssi4nzk/how-to-hit-34-02963-verified-quantum-portfolio;经 kernel data source 挂载转交)** | **34.02963** |

**自研成果(独立实现,官方验证器 PASS)**:

- **B1 invsqrt — 12.0×**:signed-digit 架构,91 qubits / 1,584 Toffoli / 45 rotations;
  official score 173,002.75;200,540,928 shots 全过,worst error/tolerance 0.9628。
- **B2 DQI — 1.244×**:自研可逆 Berlekamp–Massey RS 译码器(EEA + Chien 扫描),
  3,123 qubits、1,690,143 Toffoli、R=1.19126、102,400 shots 0 误差;
  score 19,636,955,154,112.375(基线 24.44e12 的 0.803×)。
- **B3 自研未成**:QROM 捷径证伪、E_gap 下界 763 Ha 等负结果归档;
  B3 最终采用公开 C59 包(Apache-2.0),并如实标注出处。
- 后期的高分组合包(**公开前沿 bundle**)为公开作品(cosmorin / areebbb / mrmeows 等,
  Apache-2.0),**不是本团队原创** —— 见 `results/frontier_2026_12.md`。

---

## 5. 数据获取与环境备注

本仓库只包含**代码、文档、分析记录与小体积结果**(`data/`、`submissions/`、大 `.npz`/`.kmb`
均已 gitignore)。复现需重新获取的数据(均公开):

```powershell
kaggle competitions download -c google-verifiable-quantum-circuit-compilation -p data
kaggle datasets download -d sohier/verifiable-circuit-compilation-starter-kit -p data/starter_kit
kaggle datasets download -d zongaobian/quantum-circuits-signed-digits-bmpsi-and-qrom -p data/community
kaggle datasets download -d kozykappa/quantum-ai-dataset -p data/community
```

环境:WSL2 Ubuntu-24.04 + conda-forge Python 3.13(`numpy scipy jax optax`)+ 比赛数据里的
`kickmix.so`(Linux,Python 3.13 ABI)。脚本前缀:`src/b1_*`/`src/b1v3_*` = Benchmark I,
`src/b2_*` = Benchmark II,`src/b3_*`/`src/dfthc_*` = Benchmark III,`src/kaggle_*` = 提交基础设施;
WSL 相关脚本在 `scripts/`。

**一句话给新人**:先跑通 `sample_submission` 的 1.0,再挑一个 benchmark 的成本大头开始做减法,
每一步都用官方验证器量一遍 —— 剩下的就是迭代。
