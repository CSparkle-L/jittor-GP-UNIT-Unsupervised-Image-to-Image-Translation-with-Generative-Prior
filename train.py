import jittor as jt
from jittor import nn
import jittor.dataset as dataset
import os
from PIL import Image
import numpy as np
import random
from model.content_encoder import AutoEncoder
# 注意：如果没有get_params/get_transform，替换为和PyTorch一致的transform
from torchvision import transforms  # 直接复用PyTorch的transform，确保预处理一致


jt.flags.use_cuda = 1 if jt.has_cuda else 0 

# 固定种子（完全对齐）
jt.set_seed(0)
random.seed(0)
np.random.seed(0)
#超参数
DATA_ROOT = "/root/jittor_paper_code/data/afhq/images512x512/train"  
BATCH = 1
ITER = 2000
LR = 1e-4
IMG_SIZE = 256
NCLS = 2  # cat, dog

loss_total_list = []   # 总损失
loss_rec_list = []     # 重建损失
loss_cls_list = []     # 分类损失

# 数据集预处理
class SimpleAFHQ(dataset.Dataset):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.img_paths = []
        self.labels = []
        classes = ["cat", "dog"]

        for label, cls in enumerate(classes):
            folder = os.path.join(root, cls)
            if not os.path.exists(folder):
                print(f"警告：目录 {folder} 不存在！")
                continue
            for fname in os.listdir(folder):  
                if fname.endswith(".jpg") or fname.endswith(".png"):
                    self.img_paths.append(os.path.join(folder, fname))
                    self.labels.append(label)

        self.total_len = len(self.img_paths)
        # 关键：复用PyTorch的transform，确保预处理一致
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        print("Total images:", self.total_len)

    def __getitem__(self, index):
        path = self.img_paths[index]
        label = self.labels[index]

        img = Image.open(path).convert("RGB")
        img = self.transform(img)  # 和PyTorch完全一致的预处理
        # 转换为Jittor tensor（float32）
        img = jt.array(img.numpy()).float32()
        label = jt.array(label).int64()  # 分类损失需要int64
        return img, label

    def __len__(self):
        return self.total_len


# 加载数据
dataset = SimpleAFHQ(DATA_ROOT)
dataset.set_attrs(batch_size=BATCH, shuffle=True)


# 模型+优化器
model = AutoEncoder(nf=64, ncls=NCLS)
# Adam参数显式指定，和PyTorch默认值对齐（eps=1e-8, weight_decay=0）
optimizer = nn.Adam(model.parameters(), lr=LR, eps=1e-8, weight_decay=0.0)

loss_log = []
print("Training start...")
iter_count = 0
while iter_count < ITER:
    for img, label in dataset:
        xr, ccode, mask = model(img, label)

        # 损失计算（完全对齐）
        loss_rec = jt.mean((xr - img) ** 2)
        pred = model.classify(ccode)
        loss_cls = nn.cross_entropy_loss(pred, label)
        loss = loss_rec + 0.3 * loss_cls

        optimizer.step(loss)

        loss_log.append(float(loss))
        # 记录损失（和PyTorch一致）
        loss_total_list.append(float(loss))
        loss_rec_list.append(float(loss_rec))
        loss_cls_list.append(float(loss_cls))

        if iter_count % 50 == 0:
            print(f"Iter {iter_count} | Loss: {float(loss):.6f} (Rec: {float(loss_rec):.6f}, Cls: {float(loss_cls):.6f})")

        iter_count += 1
        if iter_count >= ITER:
            break

# 保存损失文件
np.savetxt("loss_total_jittor.txt", np.array(loss_total_list))
np.savetxt("loss_rec_jittor.txt", np.array(loss_rec_list))
np.savetxt("loss_cls_jittor.txt", np.array(loss_cls_list))
np.savetxt("loss_jittor.txt", np.array(loss_log))

# 保存模型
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

