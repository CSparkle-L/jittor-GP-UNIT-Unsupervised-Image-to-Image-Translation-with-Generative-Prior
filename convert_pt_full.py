import torch
import jittor as jt
import numpy as np

torch_path = "checkpoint/dog2cat.pt"
jt_path = "checkpoint/dog2cat_converted.pkl"

# 读取 PyTorch 权重
ckpt = torch.load(torch_path, map_location="cpu")
# ===== 转换 g_ema =====

g_ema = ckpt["g_ema"]
g_jt = {}
for k, v in g_ema.items():
    g_jt[k] = jt.array(v.cpu().numpy())

# ===== 转换 sampler =====
sampler = ckpt["sampler"]
sampler_jt = {}
for k, v in sampler.items():
    sampler_jt[k] = jt.array(v.cpu().numpy())

# ===== 保存 =====
print(" 保存 Jittor 权重...")
jt.save({
    "g_ema": g_jt,
    "sampler": sampler_jt
}, jt_path)

print(" 转换完成:", jt_path)
