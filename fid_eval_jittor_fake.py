import os
import numpy as np
from PIL import Image
import jittor as jt
from jittor import nn
import torchvision.transforms as transforms
from scipy import linalg

jt.flags.use_cuda = 1 if jt.has_cuda else 0

# ==============================
# 修改这两个路径
# ==============================

REAL_PATH = "fid_eval/real"
FAKE_PATH = "fid_eval/jittor_fake"
BATCH_SIZE = 16
IMG_SIZE = 299
# ==============================
# Inception 网络
# ==============================

from torchvision.models import inception_v3

class InceptionFeature(nn.Module):
    def __init__(self):
        super().__init__()
        net = inception_v3(pretrained=True)
        net.fc = nn.Identity()
        self.net = net

    def execute(self, x):
        x = self.net(x)
        return x


model = InceptionFeature()
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])


# ==============================
# 读取文件
# ==============================

def load_images(folder):
    files = os.listdir(folder)
    images = []
    for f in files:
        path = os.path.join(folder, f)
        try:
            img = Image.open(path).convert("RGB")
            img = transform(img)
            images.append(img)
        except:
            continue
    return images


# ==============================
# 提取特征
# ==============================

def get_features(images):
    feats = []
    for i in range(0, len(images), BATCH_SIZE):
        batch = images[i:i+BATCH_SIZE]
        batch = jt.array(np.stack([img.numpy() for img in batch]))
        with jt.no_grad():
            pred = model(batch)
        feats.append(pred.numpy())
    feats = np.concatenate(feats, axis=0)
    return feats


# ==============================
# FID计算
# ==============================

def calculate_fid(mu1, sigma1, mu2, sigma2):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2*covmean)
    return fid


# ==============================
# 主程序
# ==============================

print("Loading real images...")
real_imgs = load_images(REAL_PATH)

print("Loading fake images...")
fake_imgs = load_images(FAKE_PATH)

print("Extracting real features...")
real_feats = get_features(real_imgs)

print("Extracting fake features...")
fake_feats = get_features(fake_imgs)

mu_real = np.mean(real_feats, axis=0)
sigma_real = np.cov(real_feats, rowvar=False)

mu_fake = np.mean(fake_feats, axis=0)
sigma_fake = np.cov(fake_feats, rowvar=False)

fid_value = calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)

print("=================================")
print("FID Score:", fid_value)
print("=================================")