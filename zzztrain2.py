import jittor as jt
from jittor import nn
import jittor.dataset as dataset
import os
from PIL import Image
import numpy as np
import random
from model.content_encoder import AutoEncoder
from dataset import make_dataset, get_params, get_transform

jt.flags.use_cuda = 0
# 固定种子
jt.set_seed(0)
random.seed(0)
np.random.seed(0)

# =====================
# 超参数
# =====================
DATA_ROOT = "data/afhq/images512x512/train"
BATCH = 1
ITER = 1000
LR = 1e-4
IMG_SIZE = 256
NCLS = 2  # cat, dog

# =====================
# ✅ 第一步：初始化三个损失列表（和PyTorch对应）
# =====================
loss_total_list = []   # 总损失
loss_rec_list = []     # 重建损失
loss_cls_list = []     # 分类损失

# =====================
# 自定义Dataset
# =====================
class SimpleAFHQ(dataset.Dataset):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.classes = ["cat", "dog"]   # 明确指定，避免读到别的文件夹
        self.paths = []
        self.labels = []

        for idx, cls in enumerate(self.classes):
            cls_path = os.path.join(root, cls)
            # 检查目录是否存在，避免报错
            if not os.path.exists(cls_path):
                print(f"警告：目录 {cls_path} 不存在！")
                continue
            imgs = make_dataset(cls_path)
            for p in imgs:
                self.paths.append(p)
                self.labels.append(idx)

        self.total_len = len(self.paths)
        print("Total images:", self.total_len)

    def __getitem__(self, index):
        path = self.paths[index]
        label = self.labels[index]

        img = Image.open(path).convert("RGB")
        params = get_params("resize_and_crop", IMG_SIZE, IMG_SIZE, img.size)
        transform = get_transform(params,
                                  preprocess_mode="resize_and_crop",
                                  load_size=IMG_SIZE,
                                  crop_size=IMG_SIZE,
                                  normalize=True)

        img = transform(img)
        return img.float32(), jt.array(label)

    def __len__(self):
        return self.total_len


dataset = SimpleAFHQ(DATA_ROOT)
dataset.set_attrs(batch_size=BATCH, shuffle=True)

# =====================
# 模型
# =====================
model = AutoEncoder(nf=64, ncls=NCLS)
optimizer = nn.Adam(model.parameters(), lr=LR)

loss_log = []

print("Training start...")

iter_count = 0

while iter_count < ITER:
    for img, label in dataset:
        xr, ccode, mask = model(img, label)

        loss_rec = jt.mean((xr - img) ** 2)
        pred = model.classify(ccode)
        loss_cls = nn.cross_entropy_loss(pred, label)

        loss = loss_rec + 0.5 * loss_cls

        optimizer.step(loss)

        loss_log.append(float(loss))

        # =====================
        # ✅ 第二步：每轮追加损失值到对应列表
        # =====================
        loss_total_list.append(float(loss))       # 总损失
        loss_rec_list.append(float(loss_rec))     # 重建损失
        loss_cls_list.append(float(loss_cls))     # 分类损失

        if iter_count % 50 == 0:
            # 打印更详细的损失信息（和PyTorch对齐）
            print(f"Iter {iter_count} | Loss: {float(loss):.6f} (Rec: {float(loss_rec):.6f}, Cls: {float(loss_cls):.6f})")

        iter_count += 1
        if iter_count >= ITER:
            break

# =====================
# ✅ 第三步：保存三个损失文件（和PyTorch命名对应）
# =====================
# 保存总损失
np.savetxt("loss_total_jittor.txt", np.array(loss_total_list))
# 保存重建损失
np.savetxt("loss_rec_jittor.txt", np.array(loss_rec_list))
# 保存分类损失
np.savetxt("loss_cls_jittor.txt", np.array(loss_cls_list))
# 保留原来的总损失文件（兼容旧代码）
np.savetxt("loss_jittor.txt", np.array(loss_log))

# 保存模型（额外保存损失列表，方便后续分析）
jt.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss_total_list': loss_total_list,
    'loss_rec_list': loss_rec_list,
    'loss_cls_list': loss_cls_list
}, "model_jittor.pkl")

print("Training finished.")
print("✅ 损失文件已保存：")
print("   - loss_total_jittor.txt (总损失)")
print("   - loss_rec_jittor.txt (重建损失)")
print("   - loss_cls_jittor.txt (分类损失)")
print("   - loss_jittor.txt (原总损失文件，兼容旧代码)")
print("✅ 模型已保存：model_jittor.pkl")

