"""在合成“递增序列”任务上真训一个小尺寸 Fusion，验证梯度能学出规律而非只记一批数据。"""

import csv

import torch
import torch.nn.functional as F

from modeling_fusion import FusionConfig, FusionModel, count_parameters

torch.manual_seed(1)
cfg = FusionConfig.from_json("config_tiny.json")
model = FusionModel(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
print(f"参数 {count_parameters(model)/1e6:.2f}M")


def batch(bs=8, seq=48, mod=32):
    start = torch.randint(0, mod, (bs, 1))
    steps = torch.arange(seq).unsqueeze(0)
    ids = (start + steps) % mod
    return ids.long()


def accuracy(logits, labels):
    pred = logits[:, :-1].argmax(-1)
    return (pred == labels[:, 1:]).float().mean().item()


model.train()
first = last = None
curve = []
for step in range(300):
    ids = batch()
    out = model(input_ids=ids, labels=ids)
    opt.zero_grad()
    out["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step == 0:
        first = float(out["loss"].detach())
    last = float(out["loss"].detach())
    curve.append((step, last, accuracy(out["logits"].detach(), ids)))

model.eval()
with torch.no_grad():
    ids = batch(bs=16)
    out = model(input_ids=ids)
    acc = accuracy(out["logits"], ids)

print(f"loss {first:.3f} -> {last:.3f}；留出集 next-token 准确率 {acc*100:.1f}%")
with open("train_log.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "loss", "train_acc"])
    w.writerows(curve)
print("训练曲线写入 train_log.csv")
