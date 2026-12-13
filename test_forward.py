"""小尺寸前向/反向/过拟合验证：证明这套融合结构能组合、能训练。"""

import json
import time

import torch
import torch.nn.functional as F

from modeling_fusion import FusionConfig, FusionModel, count_parameters

torch.manual_seed(0)
cfg = FusionConfig.from_json("config_tiny.json")
model = FusionModel(cfg)
print(f"tiny 参数：{count_parameters(model)/1e6:.2f}M")

B, T = 2, 16
input_ids = torch.randint(0, 200, (B, T))
input_ids[:, 2:6] = cfg.image_token_id        # 4 个图像占位
input_ids[:, 6:16] = cfg.audio_token_id       # 10 个音频占位
pixel_values = torch.randn(B, 3, 16, 16)
audio_values = torch.randn(B, cfg.audio_config.mel_bins, 40)

out = model(input_ids=input_ids, pixel_values=pixel_values,
            audio_values=audio_values, labels=input_ids)
print("logits", tuple(out["logits"].shape),
      "mtp", [tuple(x.shape) for x in out["mtp_logits"]],
      "loss", float(out["loss"]))

out["loss"].backward()
grads = sum(1 for p in model.parameters() if p.grad is not None)
print("有梯度的参数张量：", grads)

opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
model.train()
t0 = time.time()
first = last = None
for step in range(30):
    opt.zero_grad()
    o = model(input_ids=input_ids, pixel_values=pixel_values,
              audio_values=audio_values, labels=input_ids)
    o["loss"].backward()
    opt.step()
    if step == 0:
        first = float(o["loss"])
    last = float(o["loss"])
print(f"过拟合 30 步：{first:.3f} -> {last:.3f}，耗时 {time.time()-t0:.1f}s")

# 纯文本前向（不带多模态）
o2 = model(input_ids=input_ids, labels=input_ids)
print("纯文本 loss", round(float(o2["loss"]), 3))

# 单模态分别注入
o3 = model(input_ids=input_ids, pixel_values=pixel_values)
o4 = model(input_ids=input_ids, audio_values=audio_values)
print("单图 / 单音频前向 OK", tuple(o3["logits"].shape), tuple(o4["logits"].shape))

# 参数分组统计
groups = {}
for n, p in model.named_parameters():
    key = n.split(".")[0]
    groups[key] = groups.get(key, 0) + p.numel()
print("参数分组：", {k: round(v / 1e6, 2) for k, v in sorted(groups.items(), key=lambda x: -x[1])})
print("OK")
