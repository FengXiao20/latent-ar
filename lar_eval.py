# -*- coding: utf-8 -*-
"""lar_eval.py —— LATENT-AR 正路评估件（2026-12-08 从 latent_ar_q1_ctrl.py 原样抽出）

evaluate_q1：纯 q1 teacher-forced 评估（top1/top5 文本命中、cos 距离、词频监控）
rollout_q1：纯 q1 温度 Top-k 采样生成（F4 重复惩罚，rep_pen=1.0 即关闭）
抽出原则：逐字搬运、零改动；重构后用 r4 ckpt 复评对账（须复现 val 18.4%）。
"""
import json, time
from collections import Counter

import torch
import torch.nn.functional as F

from latent_ar import SEQ
from lar_common import TAU_SAMPLE, TOPK, REP_PEN, REP_WIN


def evaluate_q1(model, E, lat, spans, uniq_texts, t0, tag="val", n=1000):
    """纯 q1 teacher-forced 评估（无 round2，触发率恒 0）。"""
    B = 128
    gen = torch.Generator().manual_seed(7)
    order = torch.randperm(lat.size(0) - SEQ - 1, generator=gen)[:n]
    top1_hit = top5_hit = 0
    cos_d = 0.0
    pred_texts, true_texts = [], []
    with torch.no_grad():
        for lo in range(0, n, B):
            chunk = order[lo:lo + B]
            x = lat[chunk.unsqueeze(1) + torch.arange(SEQ)]
            truth_vec = lat[chunk + SEQ]
            q = model(x)[:, -1, :]
            cos_d += float((1 - F.cosine_similarity(q, truth_vec, dim=-1)).sum())
            logits = q @ E.T / TAU_SAMPLE
            t5i = logits.topk(5, dim=-1).indices
            t1 = t5i[:, 0]
            for r in range(chunk.size(0)):
                gt = spans[int(chunk[r] + SEQ)]
                pred_t = uniq_texts[int(t1[r])]
                top1_hit += int(pred_t == gt)
                top5_hit += int(any(uniq_texts[int(i)] == gt for i in t5i[r].tolist()))
                pred_texts.append(pred_t); true_texts.append(gt)
    pc, tc = Counter(pred_texts), Counter(true_texts)
    res = {"n": n, "top1_str_acc": round(top1_hit / n, 4),
           "top5_str_acc": round(top5_hit / n, 4),
           "cos_dist": round(cos_d / n, 4),
           "round2_trig_rate": 0.0,
           "pred_freq_top10": [[t, round(c / n, 4)] for t, c in pc.most_common(10)],
           "true_freq_top10": [[t, round(c / n, 4)] for t, c in tc.most_common(10)]}
    print(f"[q1-eval {tag}] {json.dumps({k: res[k] for k in res if k not in ('pred_freq_top10','true_freq_top10')})} ({time.time()-t0:.0f}s)", flush=True)
    return res


def rollout_q1(model, E, lat, starts, rep_pen, steps=20):
    """纯 q1 rollout；rep_pen=1.0 即无 F4 惩罚，2.0 对 F4 口径。"""
    gen = torch.Generator().manual_seed(11)
    reps = []
    with torch.no_grad():
        for s0 in starts:
            ctx = lat[s0:s0 + SEQ].unsqueeze(0)
            gen_ids, recent = [], []
            for _ in range(steps):
                q = model(ctx)[:, -1, :]
                scores = (q @ E.T / TAU_SAMPLE)[0]
                for j in recent:
                    scores[j] /= rep_pen
                v, i = scores.topk(TOPK)
                pk = F.softmax(v, dim=-1)
                pick = int(i[int(torch.multinomial(pk, 1, generator=gen))])
                gen_ids.append(pick)
                recent = (recent + [pick])[-REP_WIN:]
                nxt = E[pick:pick + 1].unsqueeze(0)
                ctx = torch.cat([ctx[:, 1:, :], nxt], dim=1)
            reps.append(round(1.0 - len(set(gen_ids)) / len(gen_ids), 4))
    return round(sum(reps) / len(reps), 4)
