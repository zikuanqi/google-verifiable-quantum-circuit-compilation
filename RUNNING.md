# 如何运行本项目

本文件说明如何从零把这个项目跑起来:环境搭建、数据准备、快速验证、三个 Benchmark
各自的运行方式,以及向 Kaggle 提交的流程。

> 项目根目录:`D:\kaggle\google-verifiable-quantum-circuit-compilation`
> 所有命令默认在这个目录下执行;WSL 命令以 `wsl -d Ubuntu-24.04 -- bash <脚本>` 形式给出。

---

## 0. 最短路径(TL;DR)

如果你只想确认环境能跑、看到一次真实打分,按下面三步:

```powershell
# ① 环境冒烟测试(WSL:Python 3.13 + kickmix + numpy/scipy/jax)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/env_smoke_test.sh

# ② 用官方验证器给三个基线完整打分(约 10–15 分钟)
#    期望:B1 = 2,076,774.23;B2 = 2.44e13;B3 = 3,355,599,588.32
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_score_full.sh

# ③ B1 最终电路:构建 + 全量验证(约 6 分钟,期望 173,002.75)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_b1_v3.sh
```

---

## 1. 前置条件

| 条件 | 说明 |
| :--- | :--- |
| Windows 10/11 + WSL2 | 计算全部在 WSL 的 Ubuntu 24.04 里进行(官方 `kickmix.so` 是 Linux 扩展) |
| 比赛数据 | `data/` 下的比赛数据(含 `kickmix/`、`verifiers/`、`sample_submission/`),见第 2 节 |
| Kaggle 账号与 token | 仅「提交」时需要;token 位于 `%USERPROFILE%\.kaggle\access_token` |
| 磁盘 | 比赛数据约 1.2 GB;starter kit 约 300 MB(可选);生成电路与中间产物数百 MB |

> 免责声明:本项目仅用于学习与竞赛研究。`data/` 下的比赛数据、`kickmix.so` 版权归
> Google Quantum AI 所有,请遵守比赛条款(见仓库 LICENSE 与比赛规则页)。

---

## 2. 数据与目录

### 2.1 目录约定

```
google-verifiable-quantum-circuit-compilation/
├── data/                 # 比赛数据(不入 git,需自行下载)
│   ├── kickmix/kickmix.so        # Python 3.13 的电路构建/模拟扩展
│   ├── verifiers/                # 三个 benchmark 的官方验证器
│   ├── sample_submission/        # 官方示例提交(可用于校准 1.0 分)
│   ├── starter_kit/              # 官方 DFTHC 训练库与基线(可选)
│   └── community/                # 公开参考解(可选,用于目标校准)
├── src/                  # 全部实现(电路构建器、模型、工具、提交基础设施)
├── scripts/              # WSL 环境、构建、验证脚本
├── kernels/              # 提交内核的配置模板
├── results/              # 生成的电路、分数 JSON、分析笔记(不入 git)
└── docs/                 # 论文全文、技术报告、配图
```

### 2.2 下载数据

```powershell
# 比赛数据(~1.2 GB:论文、kickmix.so、示例提交、验证器)
kaggle competitions download -c google-verifiable-quantum-circuit-compilation -p data
Expand-Archive data\google-verifiable-quantum-circuit-compilation.zip -DestinationPath data -Force

# 官方 starter kit(DFTHC 训练库 + 基线,可选,~300 MB)
kaggle datasets download -d sohier/verifiable-circuit-compilation-starter-kit -p data/starter_kit
Expand-Archive data\starter_kit\*.zip -DestinationPath data\starter_kit -Force

# 公开参考解(可选,仅用于目标校准;来源与许可见 docs 与 results/*.md)
kaggle datasets download -d zongaobian/quantum-circuits-signed-digits-bmpsi-and-qrom -p data/community
kaggle datasets download -d kozykappa/quantum-ai-dataset -p data/community
```

### 2.3 验证数据完整性

```powershell
# kickmix.so 应为 ELF 且能被 Python 3.13 导入
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/env_smoke_test.sh
```

期望输出包含:`Python 3.13.17`、`kickmix OK`、`numpy 2.5.4 scipy 1.18.1`、`jax 0.12.0.1`。

---

## 3. 一次性环境搭建

WSL 环境由三个脚本按顺序搭建(约 10–20 分钟,视网络):

```powershell
# ① 系统包 + venv(apt 强制 IPv4,避免镜像卡住)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_setup.sh

# ② Miniconda + conda-forge Python 3.13(numpy/scipy)——kickmix.so 用 3.13 ABI 编译
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_install_py313.sh

# ③ JAX + optax(仅 B3 的官方 DFTHC 训练器需要)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_install_jax.sh
```

环境路径固定为 `/home/kaggle/miniconda3/envs/py313/bin/python`(脚本中的 `PY` 变量)。

> **为什么必须是 Python 3.13?** 官方 `kickmix.so` 引用符号 `PyObject_ClearManagedDict`,
> 该符号由 Python 3.13 导出;用 3.12 会报 `undefined symbol`。

---

## 4. 快速验证:给官方示例提交打分

这一步用官方验证器在本地给 `sample_submission` 打分,确认环境与线上一致(基线 = 1.0)。

```powershell
# 全量版:三个基准完整打分(B1 ≈4 分钟、B2 ≈5–10 分钟、B3 ≈1 分钟)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_score_full.sh

# 冒烟版:约 2–3 分钟(B1 只测 x≤100,000;B2 只跑 4,096 shots)
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_score_samples.sh
```

期望结果(与官方文档一致):

| 基准 | 期望得分 | qubits | 备注 |
| :--- | :--- | :--- | :--- |
| B1 invsqrt | 2,076,774.23 | 260 | 200,540,928 shots 全部通过 |
| B2 DQI | 24,439,463,583,672.93 | 1,893 | R = 1.191 |
| B3 DFTHC | 3,355,599,588.32 | 730 | λ_eff = 49.301369 |

---

## 5. Benchmark I:构建 + 全量验证(约 6 分钟)

### 5.1 一键脚本

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_b1_v3.sh
```

脚本依次执行:构建 91-qubit 电路(用预计算系数表)→ 小样本功能测试 → 官方 200M shots
全量验证。**期望最终 score = 173,002.75,worst_error_over_tolerance = 0.9628**。

### 5.2 手动分步

```powershell
# 构建(自包含:运行时拟合 256 段系数,约 75–120 秒)
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation && PYTHONPATH=data/kickmix:src /home/kaggle/miniconda3/envs/py313/bin/python src/b1v3_build.py results/b1_v3.kmb'

# 官方验证(全量,约 4 分钟)
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers && PYTHONPATH=../kickmix:. /home/kaggle/miniconda3/envs/py313/bin/python invsqrt/verify_submission_invsqrt.py ../../results/b1_v3.kmb'
```

产物:`results/b1_v3.kmb`(电路)、`results/b1_v3_score.json`(官方验证 JSON)。

---

## 6. Benchmark II:DQI 译码器(进行中)

> 状态:电路构建器的 BM / Ω / √ 阶段已完成并在小实例上验证;EEA 与 Chien 扫描收尾中。
> 全尺寸电路尚未产出,以下命令在完成对应阶段后可用。

```powershell
# 构建全尺寸译码器(耗时较长,内存占用高)
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation && PYTHONPATH=data/kickmix:src /home/kaggle/miniconda3/envs/py313/bin/python src/b2_build.py results/b2_dqi.kmb'

# 快速验证(4096 shots,约 1 分钟;正式评分用默认 102,400)
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers && PYTHONPATH=../kickmix:. /home/kaggle/miniconda3/envs/py313/bin/python dqi/verify_submission_dqi.py ../../results/b2_dqi.kmb --num-shots 4096'
```

也可以用一键脚本:`scripts/wsl_b2_verify.sh`(`--num-shots 4096` 快速模式、`--no-build` 跳过构建)。

基线参考(用于对比):1,893 qubits / 5,725,461 Toffoli / R = 1.191 / 得分 2.44e13。

---

## 7. Benchmark III:DFTHC

B3 的多数分析是**纯 numpy**,可直接在 Windows 上跑;电路构建与训练需要 WSL。

### 7.1 评估一个分解(Windows 即可,约 1 分钟)

```powershell
python src\dfthc_eval.py --factorization results\b3_cand_baseline_check.npz --brot 12
```

期望输出(基线分解):`error_2 = 0.01863957063`、`Lambda = 308.4559397`、
`E_gap = 3.965477244`、`lambda_eff = 49.30136925`。

### 7.2 训练新分解(WSL + JAX)

官方 starter kit 的 Qaggle 训练器(参数:rank / bases / copies / epochs / lr / rho):

```powershell
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation && /home/kaggle/miniconda3/envs/py313/bin/python src/b3_train.py --rank 65 --bases 60 --copies 30 --epochs 1200 --lr 0.001 --rho 0.0001 --epsilon 0.010 --out results/b3_train_65_60_30.npz'
```

CPU 上每个 epoch 约 0.3–1 秒(形状越小越快);训练器目标含 λ_eff 与误差屏障,
产出 `.npz`(U / W / H2_I / …)可交给 `b3_quantize.py` 量化。

### 7.3 量化与打包提交格式(WSL)

```powershell
# 量化:扫描 brot、搜索 Givens 树,产出完整提交 npz(含 angle_words / brot / batch_size)
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation && PYTHONPATH=data/kickmix:src /home/kaggle/miniconda3/envs/py313/bin/python src/b3_quantize.py results/b3_work_65_60_30_opt_ckpt.npz --brot 10 12'

# 生成 ANGLE 电路族(kickmix);--brot / --batch-size 必须与角度表匹配
wsl -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation && PYTHONPATH=data/kickmix:src /home/kaggle/miniconda3/envs/py313/bin/python src/b3_angle_build.py results/b3_cand_baseline_check.npz results/b3_angles --brot 12 --batch-size 8'
```

期望输出:10 条电路,每条 **3,974 Toffoli / 119 qubits**(与基线 ANGLE 电路一致)。

### 7.4 基线电路复现(验证 ANGLE 构建器正确)

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/wsl_test_b3_angle.sh
```

期望:重建的 10 条 `angle_k` 电路经官方验证器打分 = **3,355,599,588.32**(与基线一致)。

---

## 8. 提交到 Kaggle(「内核代理」管道)

> 背景:本机网络无法访问 Google Cloud Storage(提交必须经 GCS),因此改由 Kaggle
> 网络内的脚本内核完成「构建 → 打包 → 提交」,本地只通过 API 触发与轮询。

### 8.1 准备

- 需要有可用的 Kaggle access token:`%USERPROFILE%\.kaggle\access_token`(登录 Kaggle → Settings → API → Create New Token);
- 提交计数:每账号每天最多 5 次;评分约 45 分钟。

### 8.2 选择提交内容(配置)

配置文件在 `kernels/` 下,格式见 `src/gen_submit_kernel.py` 头部注释:

| 配置 | 内容 |
| :--- | :--- |
| `kernels/config_b1v2.json` | B1 v2 + 基线 B2/B3 |
| `kernels/config_b1v3.json` | **B1 v3(当前最优)+ 基线 B2/B3** |
| `kernels/config_b1v3_b2.json` | B1 v3 + B2 + 基线 B3(B2 完成后使用) |

### 8.3 提交三步

```powershell
# ① 生成内核脚本(把构建源码内联进脚本)
python src\gen_submit_kernel.py --config kernels\config_b1v3.json

# ② 上传内核并触发一次运行
python src\kaggle_kernel.py "zikuanqi/submit-helper" "kernels\submit_helper\submit_helper.py" --run

# ③ 若提示 409(已有会话在跑):先取消再重试
python src\kaggle_kernel_rerun.py "zikuanqi/submit-helper" 362765547
```

### 8.4 查看结果

```powershell
# 内核日志(应包含 SUBMITTED OK)
python src\kaggle_kernel_log.py "zikuanqi/submit-helper"

# 排行榜提交状态与分数
kaggle competitions submissions -c google-verifiable-quantum-circuit-compilation
```

当前最优提交(参考):`B1 v3 + 基线 B2/B3` → **publicScore 2.28970**。

---

## 9. 常见问题

| 现象 | 原因与处理 |
| :--- | :--- |
| `ImportError: undefined symbol: PyObject_ClearManagedDict` | 用了 Python 3.12;改用 py313 环境(第 3 节脚本) |
| `apt-get update` 卡住 / pip 很慢 | 网络问题;apt 已强制 IPv4;可重跑对应安装脚本 |
| 提交上传卡死 / 403、连接被重置 | 本机无法访问 Google 存储;改用第 8 节「内核代理」管道 |
| `create_kernel_session` 返回 409 | 已有内核会话在跑;用 `kaggle_kernel_rerun.py` 先取消再重试 |
| B1 验证很慢(200M shots) | 正常,约 4 分钟;调试时可用 `--shots-per-x` 相应参数或先跑小样本测试脚本 |
| B2 构建占内存大 | 全尺寸电路有数千万门;构建前确认内存充足,或先用小实例 `--m 255 --n 22 --degree 8` 调试 |
| B3 训练 e2 达标但 E_gap 很大 | 已知问题;λ_eff 不可用,参考 `results/b3_run_*.log` 与报告第 7 章的分析 |

---

## 10. 脚本索引

| 脚本 | 作用 |
| :--- | :--- |
| `scripts/env_smoke_test.sh` | 环境冒烟测试(python/kickmix/numpy/jax) |
| `scripts/wsl_setup.sh` | WSL 系统包 + venv |
| `scripts/wsl_install_py313.sh` | conda-forge Python 3.13 环境 |
| `scripts/wsl_install_jax.sh` | JAX + optax |
| `scripts/wsl_score_samples.sh` | 冒烟打分(B1 x≤100k / B2 4096 shots / B3 全量,约 2–3 分钟) |
| `scripts/wsl_score_full.sh` | 三个基线官方验证器全量打分 |
| `scripts/wsl_b1_v3.sh` | B1 v3 构建 + 功能测试 + 全量验证 |
| `scripts/wsl_b2_verify.sh` | B2 构建 + 官方验证(`--num-shots` / `--no-build`) |
| `scripts/wsl_test_b3_angle.sh` | 重建基线 ANGLE 电路并用官方验证器复核 |
| `scripts/wsl_b3_train_timing.sh` | 官方 DFTHC 训练器计时测试 |
| `src/b1v3_build.py` | B1 电路构建器(自包含,运行时拟合系数) |
| `src/b2_build.py` | B2 译码器构建器 |
| `src/b3_angle_build.py` | ANGLE_k 电路族构建器 |
| `src/dfthc_eval.py` | B3 官方指标评估(纯 numpy) |
| `src/b3_train.py` / `src/b3_quantize.py` | B3 训练 / 量化 |
| `src/gen_submit_kernel.py` / `src/kaggle_kernel.py` | 提交内核生成 / 上传 / 触发 |
| `src/kaggle_kernel_log.py` / `src/kaggle_kernel_rerun.py` | 内核日志 / 会话取消重跑 |

---

## 附:项目当前可复现的结论

| 项目 | 命令 | 期望结果 |
| :--- | :--- | :--- |
| 环境可用 | `scripts/env_smoke_test.sh` | Python 3.13.17 + kickmix OK + jax 0.12 |
| 基线 B1 | `scripts/wsl_score_full.sh` | 2,076,774.23 |
| 基线 B2 | 同上 | 2.44e13 |
| 基线 B3 | 同上 | 3,355,599,588.32 |
| B1 最终电路 | `scripts/wsl_b1_v3.sh` | **173,002.75(12.0×)** |
| B3 基线电路重建 | `scripts/wsl_test_b3_angle.sh` | 3,355,599,588.32(与基线一致) |
