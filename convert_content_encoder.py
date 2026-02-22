import torch
import jittor as jt
from model.content_encoder import ContentEncoder

pt_path = "./checkpoint/content_encoder.pt"
save_path = "./checkpoint/content_encoder_converted.pkl"

#加载 PyTorch 权重
ckpt = torch.load(pt_path, map_location="cpu")
if isinstance(ckpt, dict) and "state_dict" in ckpt:
    ckpt = ckpt["state_dict"]
# 去 module.
new_ckpt = {}
for k, v in ckpt.items():
    k = k.replace("module.", "")
    new_ckpt[k] = v

print("\n===== PyTorch 权重key示例 =====")
for i, k in enumerate(new_ckpt.keys()):
    print(k)
    if i > 20:
        break

model = ContentEncoder()
jt_state = model.state_dict()

converted = {}
# 开始转换 
for k in jt_state.keys():

    if k in new_ckpt:
        converted[k] = jt.array(new_ckpt[k].cpu().numpy())
        print("匹配:", k)
        continue

    if "weight" in k:
        sn_key = k.replace("weight", "weight_orig")
        if sn_key in new_ckpt:
            converted[k] = jt.array(new_ckpt[sn_key].cpu().numpy())
            print("SN映射:", sn_key, "->", k)
            continue

    print("缺失:", k)

model.load_state_dict(converted)

jt.save(model.state_dict(), save_path)

print("\n 转换完成:", save_path)
