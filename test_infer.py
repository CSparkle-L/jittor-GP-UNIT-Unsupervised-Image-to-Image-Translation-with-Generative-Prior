import jittor as jt
import numpy as np

from model.content_encoder import ContentEncoder
from model.generator import Generator

jt.flags.use_cuda = 0

# 1️⃣ 创建模型
contentE = ContentEncoder()
net = Generator()

contentE.load("checkpoint/content_encoder.pkl")
net.load("checkpoint/dog2cat_converted.pkl")

contentE.eval()
net.eval()

# 2️⃣ 构造输入
np.random.seed(0)

image = np.random.randn(1, 3, 256, 256).astype(np.float32)
style = np.random.randn(1, 3, 256, 256).astype(np.float32)

image = jt.array(image)
style = jt.array(style)

# 3️⃣ 先过 content encoder
with jt.no_grad():
    content_feature = contentE(image, get_feature=True)

    out, masks = net(content_feature, style)

print("输出shape:", out.shape)
print("输出均值:", out.mean().item())
print("输出std:", out.std().item())
