# -*- coding: utf-8 -*-
"""latent_ar_r4.py —— LATENT-AR r4：q1-only + 8000 步 + F4（2026-12-08 TA 拍板）

合并两笔已判明的收益：
  ① q1-only（q1 对照实验判明：round2 在 128 维小模型上伪需求，砍掉 val +1.6）
  ② 8000 步（r3.2 判明：置信度随训练变锐，词频浓度/重复率质变）
  ③ 保留 F4 rollout 重复惩罚（r3.2 重复率 3.75% 的合奏成分）
预登记预期（两条收益线性叠加估计）：val ~18-19%、词频浓度 ~0.26、重复率 ~4%。
判决（2026-12-08）：val 18.4%/top5 28.3% 新高、词频浓度 0.163 重叠 8/10、
rollout 重复率 2.5%——LATENT-AR 当前最优基线。
架构=latent_ar.py 的 LatentAR 原生块（无 round2、无残差）。
公共件在 lar_common.py（数据切分/E 库/CE/超参）+ lar_eval.py（评估/rollout）。
"""
import json, os, time
import torch
from latent_ar import (LatentAR, build_spans, encode_spans, CORPUS, CKPT,
                       SEQ, D_MODEL, _try_lock)
from lar_common import (doc_split, build_library, ce_loss, eff_rank,
                        TAU_LOSS, TAU_SAMPLE, TOPK, REP_PEN, REP_WIN,
                        BATCH, LR)
from lar_eval import evaluate_q1, rollout_q1

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CKPT = os.path.join(HERE, "latent_ar_r4_ckpt.pth")
OUT_JSON = os.path.join(HERE, "latent_ar_r4_eval.json")
STEPS = 8000


def main():
    lock = _try_lock("train_r4")
    if lock is None:
        return
    try:
        _main_body()
    finally:
        os.remove(lock)


def _main_body():
    t0 = time.time()
    torch.manual_seed(42)
    text = open(CORPUS, encoding="utf-8").read()
    tr_text, va_text, n_docs, n_val = doc_split(text)
    tr_spans = build_spans(tr_text); va_spans = build_spans(va_text)
    print(f"[r4] docs={n_docs} val_docs={n_val} spans tr={len(tr_spans)} "
          f"va={len(va_spans)}", flush=True)
    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    tr_lat = encode_spans(dec, tr_spans); va_lat = encode_spans(dec, va_spans)
    E, uniq, uid_map = build_library(dec, tr_spans)
    uid_arr = torch.tensor([uid_map[s] for s in tr_spans])
    print(f"[r4] E V={len(uniq)} EffRank={eff_rank(E):.1f} steps={STEPS} "
          f"({time.time()-t0:.0f}s)", flush=True)

    model = LatentAR()                     # q1-only：原生块，无 round2
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    N = tr_lat.size(0)
    rng = torch.Generator().manual_seed(9)
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N - SEQ - 1, (BATCH,), generator=rng)
        z = tr_lat[idx.unsqueeze(1) + torch.arange(SEQ + 1)]
        x_seq = z[:, :-1, :]
        y_lab = uid_arr[idx.unsqueeze(1) + torch.arange(1, SEQ + 1)]
        q1 = model(x_seq)
        loss = ce_loss(q1.reshape(-1, D_MODEL), E, y_lab.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print(f"  step {step:4d} CE={float(loss):.4f} {time.time()-t0:.0f}s", flush=True)

    torch.save({"model_state": model.state_dict(),
                "meta": {"steps": STEPS, "arch": "q1-only LatentAR (no round2)",
                         "V_E": len(uniq), "tau_loss": TAU_LOSS,
                         "tau_sample": TAU_SAMPLE, "topk": TOPK,
                         "rep_pen": REP_PEN, "rep_win": REP_WIN}}, OUT_CKPT)

    ev = evaluate_q1(model, E, va_lat, va_spans, uniq, t0, tag="val")
    tr = evaluate_q1(model, E, tr_lat[:20000], tr_spans[:20000], uniq, t0,
                     tag="train_head")
    starts = [s for s in [8, 500, 2000, 5000, 9000, 13000, 16000, 19500]
               if s + SEQ < tr_lat.size(0)][:8]
    ro_norep = rollout_q1(model, E, tr_lat, starts, rep_pen=1.0)
    ro_rep = rollout_q1(model, E, tr_lat, starts, rep_pen=REP_PEN)
    out = {"val": ev, "train_head": tr,
           "rollout_noF4": {"repeat_rate": ro_norep},
           "rollout_F4": {"repeat_rate": ro_rep, "rep_pen": REP_PEN},
           "E_V": len(uniq), "E_eff_rank": round(eff_rank(E), 2),
           "steps": STEPS, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(OUT_JSON, "w"), ensure_ascii=False, indent=1)
    print(f"[r4] rollout noF4={ro_norep} F4={ro_rep}", flush=True)
    print("[r4] saved", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
