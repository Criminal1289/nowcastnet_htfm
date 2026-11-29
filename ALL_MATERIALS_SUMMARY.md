# 实验材料汇总（纯表格与图片）

## 表 1：模型配置总览（10 核心 NWP 变量严格对齐）

| 组别 | 模型 | NWP 输入 | 瓶颈层 / 训练方式 | 参数量（可训） | 最优 `best.pt` | Val `csi_mean` | 运行目录 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **①** | `nowcast` (Radar) | 无 | 原版 `Noise_Projector`（端到端） | `34.81M` | `ep39` | `0.2455` | `runs/nowcastnet_20261125205256` |
| **②** | `nowcast` (Radar+NWP 10var) | 10 核心变量 × 2 时效 | 原版 `Noise_Projector`（端到端） | `34.82M` | `ep31` | `0.2727` | `runs/nowcastnet_nwp_20261127101552` |
| **③** | `nowcast_htfm` (Radar) | 无 | `NWPHTFMPerturbationProjector`（端到端） | `16.12M` | `ep39` | `0.2416` | `runs/nowcastnet_htfm_20261126133859` |
| **④** | `nowcast_htfm` (Radar+NWP 10var) | 相同 10 核心变量 | `NWPHTFMPerturbationProjector`（端到端） | `16.12M` | `ep23` | `0.2667` | `runs/nowcastnet_htfm_20261125205255` |
| **⑤** | `nowcast_htfm` 冻结Evo (Radar) | 无 | `NWPHTFMPerturbationProjector`（三阶段冻结 `EvoNet`） | `16.12M (7.26M)` | `ep15` | `0.2347` | `runs/nowcastnet_htfm_20261128144845` |
| **⑥** | `nowcast_htfm` 冻结Evo (Radar+NWP 10var) | 相同 10 核心变量 | `NWPHTFMPerturbationProjector`（三阶段冻结 `EvoNet`） | `16.12M (7.26M)` | `ep33` | `0.2607` | `runs/nowcastnet_htfm_20261128144842` |

---

## 表 2：测试集全阈值性能指标汇总表（`split=test, n=538`）

| 阈值 (mm/6min) | 模型 | **POD** | **CSI** | ETS | HSS | BIAS | FSS | FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0.10** | `nowcast` (Radar, ep39) | 0.455 | 0.373 | 0.270 | 0.435 | 0.675 | 0.570 | 0.326 |
| | `nowcast` (Radar+NWP 10var, ep31) | 0.490 | 0.396 | 0.290 | 0.455 | 0.729 | 0.598 | 0.328 |
| | `nowcast_htfm` (Radar, ep39) | 0.473 | 0.394 | 0.293 | 0.462 | 0.676 | 0.600 | **0.300** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | 0.517 | 0.404 | 0.292 | 0.455 | 0.797 | 0.608 | 0.352 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | **0.565** | **0.435** | **0.320** | **0.486** | **0.864** | **0.631** | 0.346 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.540 | 0.426 | 0.315 | 0.482 | 0.810 | 0.627 | 0.333 |
| **0.50** | `nowcast` (Radar, ep39) | 0.211 | 0.170 | 0.147 | 0.260 | 0.459 | 0.330 | 0.539 |
| | `nowcast` (Radar+NWP 10var, ep31) | **0.307** | **0.218** | **0.188** | **0.318** | **0.717** | **0.365** | 0.571 |
| | `nowcast_htfm` (Radar, ep39) | 0.215 | 0.174 | 0.151 | 0.267 | 0.450 | 0.342 | **0.523** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | 0.254 | 0.187 | 0.159 | 0.277 | 0.614 | 0.336 | 0.586 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.156 | 0.127 | 0.107 | 0.197 | 0.381 | 0.273 | 0.592 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.212 | 0.160 | 0.135 | 0.240 | 0.536 | 0.320 | 0.605 |
| **1.00** | `nowcast` (Radar, ep39) | 0.150 | 0.123 | 0.114 | 0.207 | 0.367 | 0.249 | 0.591 |
| | `nowcast` (Radar+NWP 10var, ep31) | **0.221** | **0.159** | **0.146** | **0.256** | **0.610** | 0.285 | 0.637 |
| | `nowcast_htfm` (Radar, ep39) | 0.161 | 0.132 | 0.123 | 0.221 | 0.380 | 0.260 | **0.575** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | 0.212 | 0.152 | 0.140 | 0.246 | 0.599 | **0.286** | 0.647 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.117 | 0.096 | 0.088 | 0.163 | 0.330 | 0.218 | 0.645 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.162 | 0.122 | 0.111 | 0.201 | 0.487 | 0.257 | 0.667 |
| **2.00** | `nowcast` (Radar, ep39) | 0.100 | 0.084 | 0.081 | 0.151 | 0.287 | 0.165 | 0.651 |
| | `nowcast` (Radar+NWP 10var, ep31) | 0.141 | 0.108 | 0.103 | 0.188 | 0.452 | 0.205 | 0.687 |
| | `nowcast_htfm` (Radar, ep39) | 0.124 | 0.103 | 0.099 | 0.181 | 0.329 | 0.186 | **0.625** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | **0.170** | **0.121** | **0.116** | **0.208** | **0.568** | **0.224** | 0.702 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.091 | 0.075 | 0.071 | 0.134 | 0.308 | 0.157 | 0.704 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.124 | 0.094 | 0.090 | 0.165 | 0.444 | 0.193 | 0.720 |
| **4.00** | `nowcast` (Radar, ep39) | 0.046 | 0.040 | 0.039 | 0.075 | 0.195 | 0.092 | 0.766 |
| | `nowcast` (Radar+NWP 10var, ep31) | 0.054 | 0.045 | 0.045 | 0.085 | 0.246 | 0.111 | 0.780 |
| | `nowcast_htfm` (Radar, ep39) | 0.072 | 0.060 | 0.058 | 0.111 | 0.280 | 0.116 | **0.743** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | **0.094** | **0.069** | **0.067** | **0.126** | **0.463** | **0.142** | 0.796 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.053 | 0.044 | 0.043 | 0.083 | 0.256 | 0.101 | 0.791 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.075 | 0.056 | 0.054 | 0.103 | 0.410 | 0.127 | 0.818 |
| **8.00** | `nowcast` (Radar, ep39) | 0.004 | 0.004 | 0.004 | 0.008 | 0.055 | 0.149 | 0.926 |
| | `nowcast` (Radar+NWP 10var, ep31) | 0.003 | 0.003 | 0.003 | 0.006 | 0.049 | **0.176** | 0.940 |
| | `nowcast_htfm` (Radar, ep39) | **0.019** | **0.016** | **0.016** | **0.031** | 0.211 | 0.169 | **0.909** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | 0.015 | 0.013 | 0.013 | 0.025 | 0.189 | 0.166 | 0.921 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.007 | 0.006 | 0.006 | 0.012 | 0.075 | 0.150 | 0.912 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.016 | 0.012 | 0.012 | 0.023 | **0.349** | 0.154 | 0.954 |
| **16.00** | `nowcast` (Radar, ep39) | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.665 | 1.000 |
| | `nowcast` (Radar+NWP 10var, ep31) | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 | 0.667 | 1.000 |
| | `nowcast_htfm` (Radar, ep39) | 0.000 | 0.000 | 0.000 | 0.000 | 0.136 | 0.608 | **0.999** |
| | `nowcast_htfm` (Radar+NWP 10var, ep23) | 0.000 | 0.000 | 0.000 | 0.000 | 0.004 | 0.667 | 1.000 |
| | `nowcast_htfm` 冻结Evo (Radar, ep15) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.673** | 1.000 |
| | `nowcast_htfm` 冻结Evo (Radar+NWP 10var, ep33) | 0.000 | 0.000 | 0.000 | 0.000 | **0.732** | 0.556 | 1.000 |

---

## 表 3：验证阶段 3 项排雷实测

| 排查项 | 模型 / 权重 | 对比设置 | Loss | `csi_mean` | `csi_4.0` | 补充指标 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1. 验证随机性 | 全部 4 权重 | 两次前向 `max_diff` | — | — | — | `0.0` |
| 2. BatchNorm 漂移 | `nowcast_htfm` `best(ep23)` | `val_301` `eval()` vs `BN.train()` | `0.3689` vs `0.3693` | `0.2660` vs `0.2564` | `0.144` vs — | — |
| 2. BatchNorm 漂移 | `nowcast_htfm` `last(ep99)` | `val_301` `eval()` vs `BN.train()` | `0.3801` vs `0.3776` | `0.2380` vs `0.2383` | `0.084` vs — | — |
| 2. BatchNorm 漂移 | `nowcast` 10var `best(ep31)` | `val_301` `eval()` vs `BN.train()` | `0.3698` vs `0.3699` | `0.2743` vs `0.2596` | — | — |
| 2. BatchNorm 漂移 | `nowcast` 10var `last(ep99)` | `val_301` `eval()` vs `BN.train()` | `0.3807` vs `0.3781` | `0.2271` vs `0.2303` | — | — |
| 3. 训练集进 `validate()` | `nowcast_htfm` `best → last` | `train_128` (`eval()`) | `0.3570 → 0.3135` | `0.3047 → 0.4124` | `0.178 → 0.326` | `NaN=0, neg=0` |
| 3. 训练集进 `validate()` | `nowcast_htfm` `best → last` | `train_301` (`eval()`) | `0.3578 → 0.3295` | `0.2760 → 0.3453` | `0.169 → 0.275` | `NaN=0, neg=0` |
| 3. 训练集进 `validate()` | `nowcast_htfm` `best → last` | `val_301` (`eval()`) | `0.3689 → 0.3801` | `0.2660 → 0.2380` | `0.144 → 0.084` | `reg=0.0282(7.6%), soft_csi=0.3406(92.4%)` |
| 3. 训练集进 `validate()` | `nowcast` 10var `best → last` | `train_128` (`eval()`) | `0.3442 → 0.3042` | `0.3374 → 0.4310` | — | `NaN=0, neg=0` |
| 3. 训练集进 `validate()` | `nowcast` 10var `best → last` | `val_301` (`eval()`) | `0.3698 → 0.3807` | `0.2743 → 0.2271` | — | — |

---

## 表 4：Stage 1 `EvoNet` 两步预训练验证指标（`val_301`）

| 阶段 | Best Epoch | `val_loss` | `csi_mean` | `persist` | 相对静止增益 | `0.1` | `0.5` | `1.0` | `2.0` | `4.0` | 雨区光流 (px/6min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1a（纯光流，生消=0） | `ep23` | 0.3972 | 0.1882 | 0.1265 | +0.0616 | 0.348 | 0.252 | 0.223 | 0.118 | 0.000 | 4.02 |
| Stage 1b（光流锁死 + 生消） | `ep17` | 0.3874 | 0.2258 | 0.1265 | +0.0993 | 0.372 | 0.251 | 0.221 | 0.175 | 0.110 | 4.02 (锁定) |

---

## 图 1：四组主模型 Train/Val Loss 与 Val CSI 对齐曲线

![Loss vs CSI alignment](plots_2d/loss_vs_csi_alignment.png)

## 图 2：四组主模型分阈值 Val CSI 与 Val BIAS 曲线

![Val early stop by threshold](plots_2d/val_early_stop_by_threshold.png)

## 图 3：Stage 1a（纯光流+矢量）与 Stage 1b（光流锁定+生消）空间验收图

![Stage 1 EvoNet flow check](plots_2d/evo_stage1_check.png)

## 图 4：Stage 1a/1b 及 Stage 2 冻结 `EvoNet` vs 端到端 Train/Val 曲线对比

![Stage 1 and Stage 2 curves](plots_2d/stage2_frozen_evo_curves.png)

## 图 5：2D 降水预报个例 1（Truth + 4 组 10 变量对齐模型）

![Case 01 2D forecast](plots_2d/case_01_2d.png)

## 图 6：2D 降水预报个例 2

![Case 02 2D forecast](plots_2d/case_02_2d.png)

## 图 7：2D 降水预报个例 3

![Case 03 2D forecast](plots_2d/case_03_2d.png)

## 图 8：早停最优权重（`ep23`）vs 过拟合末期权重（`ep99`）个例对比

![Case 01 ep23 vs ep99](plots_2d/case_01_ep_compare.png)
