# LATENT-AR —— 隐空间自回归（正路主线）

![JEPA](https://img.shields.io/badge/Tag-JEPA-blue) ![Latent-Space-Prediction](https://img.shields.io/badge/Tag-Latent--Space--Prediction-blueviolet) ![CPU--Training](https://img.shields.io/badge/Tag-CPU--Training-green) ![AI--Alignment](https://img.shields.io/badge/Tag-AI--Alignment-orange) ![Mixture--of--Vector--Experts](https://img.shields.io/badge/Tag-Mixture--of--Vector--Experts-red)

冻结 JEPA encoder 的表征空间里做自回归：模型读 32 步 latent 窗口，预测下一个
span 落在 17k 类文本库 E 的哪一条。这是风小体系里"生成"能力的地基。

**当前最优 = r4**（2026-12-08）：val top1 **18.4%** / top5 28.3% / cos_dist 0.65 /
rollout 重复率 2.5% / 词频前10浓度 0.163（与真实重叠 8/10）。

## 实验账本（128 维 CPU 小模型）

| 版本 | 配置 | val top1 | 要点 |
|---|---|---|---|
| r2 | 骨架短训 2000 步 | （holdout 0%） | 重复率 46%，"会动但走不远" |
| r3 | 文档级切分 + E 库分类头 + 双轮修订 | 15.1% | 泛化墙破；round2 触发率 93-100% |
| r3.1 | 五修复轮（F1-F5） | 7.4% | F3 逆词频是净负优化，双目标双输 |
| r3.2 | 关 F3 + 8000 步 | 17.3% | 词频浓度 0.70→0.26，质变在分布形态 |
| q1 对照 | 同预算砍掉 round2 | 16.7% | **双轮修订判伪需求（三柱定罪）** |
| **r4** | q1-only + 8000 步 + F4 | **18.4%** | 两笔收益合并，预登记 18-19% 兑现 |

q1 对照判决书与双轮修订（RecurrentAR）实验线代码独立存放于
[latent-ar-round2](https://github.com/FengXiao20/latent-ar-round2)。
**注意：伪需求判决的适用域是 128 维/4 层小模型**——上大模型后 Recururrent Depth
需用同样对照法重新验证。

## 文件清单

| 文件 | 说明 |
|---|---|
| `latent_ar_r4.py` | 主训练脚本（train 一条命令：训练+评估+rollout） |
| `latent_ar.py` | LatentAR 块、span 切分/编码、实例锁、常量 |
| `lar_common.py` | 超参 + 文档切分 + E 库 + CE 损失 + 监控工具 |
| `lar_eval.py` | 纯 q1 评估（top1/top5/词频）+ Top-k 采样 rollout |
| `l4_decode.py` / `sp_jepa.py` | 冻结 v5.1.1 encoder 加载链 |
| `latent_ar_r4_ckpt.pth` + `latent_ar_r4_eval.json` | r4 权重 + 全账 |
| `input_augmented_fengxiao.txt` | 语料（2366 篇文档，79,601 span，去重 17,836） |
| `verify_refactor.py` | 重构对账脚本（复评数值逐位一致 → PASS） |

## 运行（纯 CPU，torch >= 2.0）

```bash
python3 latent_ar_r4.py        # 训练 8000 步 + 自动评估（约 30 分钟）
```

依赖的数据文件已随仓库附带：`input_augmented_fengxiao.txt`（语料）与
`checkpoints_spjepa_v511_archive/checkpoints_spjepa/fengxiao_best.pth`
（冻结 encoder 权重，4.7MB）。

## 调参入口（lar_common.py）

`TAU_LOSS=0.07`（CE 温度）、`TAU_SAMPLE=0.5`（采样温度）、`TOPK=5`、
`REP_PEN=2.0/REP_WIN=3`（重复惩罚）、`BATCH=16, LR=3e-4`、步数在
`latent_ar_r4.py` 的 `STEPS=8000`。

## 下一步候选（机器到位后）

1. 容量扩容（D_MODEL/层数），q1 对照法重验双轮修订
2. 语料扩容——14.3 万字符对大模型是料荒，扩数据优先级可能高于扩模型
3. τ_sample/conf 重标定、长文本生成质量评估（连 200+ span 看语义漂移）
