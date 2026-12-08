import json, time, torch
from latent_ar import LatentAR, build_spans, encode_spans, CORPUS, CKPT, SEQ
from lar_common import doc_split, build_library, eff_rank, REP_PEN
from lar_eval import evaluate_q1, rollout_q1
t0 = time.time()
torch.manual_seed(42)
text = open(CORPUS, encoding="utf-8").read()
tr_text, va_text, _, _ = doc_split(text)
tr_spans = build_spans(tr_text); va_spans = build_spans(va_text)
from l4_decode import RetrievalDecoder
dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
tr_lat = encode_spans(dec, tr_spans); va_lat = encode_spans(dec, va_spans)
E, uniq, uid_map = build_library(dec, tr_spans)
model = LatentAR()
model.load_state_dict(torch.load("latent_ar_r4_ckpt.pth", map_location="cpu", weights_only=False)["model_state"])
model.eval()
ev = evaluate_q1(model, E, va_lat, va_spans, uniq, t0, tag="val")
tr = evaluate_q1(model, E, tr_lat[:20000], tr_spans[:20000], uniq, t0, tag="train_head")
starts = [8, 500, 2000, 5000, 9000, 13000, 16000, 19500]
starts = [s for s in starts if s + SEQ < tr_lat.size(0)][:8]
print("rollout noF4=", rollout_q1(model, E, tr_lat, starts, rep_pen=1.0), "F4=", rollout_q1(model, E, tr_lat, starts, rep_pen=REP_PEN))
old = json.load(open("latent_ar_r4_eval.json"))
match = (ev["top1_str_acc"]==old["val"]["top1_str_acc"] and ev["top5_str_acc"]==old["val"]["top5_str_acc"]
         and ev["cos_dist"]==old["val"]["cos_dist"] and tr["top1_str_acc"]==old["train_head"]["top1_str_acc"]
         and ev["pred_freq_top10"]==old["val"]["pred_freq_top10"])
print("对账:", "PASS 逐位一致" if match else "FAIL 不一致!")
