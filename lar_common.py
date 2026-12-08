# -*- coding: utf-8 -*-
"""lar_common.py —— LATENT-AR 正路公共件（2026-12-08 从 latent_ar_r3.py 原样抽出）

内容：超参常量 + 文档切分 + E 库构建 + CE 损失 + 监控工具。
抽出原则：逐字搬运、零改动（0.0.4 对照法：重构后复评数值必须逐位一致）。
正路（q1-only）与双轮修订实验线共用本模块。
"""
import random

import torch
import torch.nn.functional as F

TAU_LOSS = 0.07      # CE 温度（CLIP 惯例）
TAU_SAMPLE = 0.5     # 采样温度
TOPK = 5             # Top-k 宽度
CONF_RATIO = 1.2     # 相对置信度阈值 top1/(top2+1e-9) < 1.2 触发二轮（round2 线用）
IDF_POW = 0.0        # 逆词频指数（F3，round2 线用；0=关闭）
REP_PEN = 2.0        # rollout 重复惩罚强度（F4）
REP_WIN = 3          # 重复惩罚回看窗口
BATCH, LR, STEPS = 16, 3e-4, 8000
N_VAL_EVAL = 1000    # teacher-forced 验证样本数


# ---------- 整篇文档切分（Req1a） ----------
def doc_split(text, val_frac=0.10, seed=42):
    docs = text.split("\n\n")
    rng = random.Random(seed)
    ids = list(range(len(docs)))
    rng.shuffle(ids)
    n_val = int(len(docs) * val_frac)
    val_ids = set(ids[:n_val])
    tr = [d for i, d in enumerate(docs) if i not in val_ids]
    va = [d for i, d in enumerate(docs) if i in val_ids]
    return "\n\n".join(tr), "\n\n".join(va), len(docs), n_val


# ---------- 冻结 E 库（Req1b：训练集去重 span 文本 → 向量） ----------
def build_library(dec, train_spans):
    from latent_ar import encode_spans
    uniq = sorted(set(train_spans))               # 排序保证确定性
    lat = encode_spans(dec, uniq)                 # (V, d) 已归一化（encode_spans 输出）
    E = lat.detach().clone()                      # 冻结：纯数据张量，无梯度
    uid = {s: i for i, s in enumerate(uniq)}
    return E, uniq, uid


def class_weights(tr_spans, uid_map):
    """F3：逆词频类别权重 w = 1/count^IDF_POW，均值归一到 1。"""
    from collections import Counter
    cnt = Counter(tr_spans)
    w = torch.tensor([1.0 / (cnt[t] ** IDF_POW) for t in sorted(cnt)])
    w = w / w.mean()
    return w


def ce_loss(q, E, labels, weight=None):
    """q (N,d) 归一化；labels (N,) 类 id（-1 忽略）。logits=cos(q,E)/τ。F3 带权重。"""
    logits = q @ E.T / TAU_LOSS
    return F.cross_entropy(logits, labels, weight=weight, ignore_index=-1)


# ---------- 监控（Req2.2） ----------
def eff_rank(E):
    """E (V,d) 协方差矩阵的有效秩：exp(谱熵)。"""
    z = E - E.mean(0, keepdim=True)
    cov = (z.T @ z) / z.size(0)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    p = eig / eig.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())


def topk_probs(q, E, k=5):
    logits = q @ E.T / TAU_SAMPLE
    probs = F.softmax(logits, dim=-1)
    v, i = probs.topk(k, dim=-1)
    return i, v
