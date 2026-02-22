import os
import jittor as jt
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

from model.content_encoder import ContentEncoder
from model.generator import Generator

jt.flags.use_cuda = 1 if jt.has_cuda else 0

# ======================
# 路径（用你真实的）
# ======================

CONTENT_PATH = "checkpoint/content_encoder_converted.pkl"
GEN_PATH = "checkpoint/dog2cat_converted.pkl"

DATA_PATH = "data/afhq/images512x512/train/dog"
SAVE_DIR = "generated_images"

NUM_IMAGES = 100
IMG_SIZE = 256

os.makedirs(SAVE_DIR, exist_ok=True)

# ======================
# 加载模型（和 inference.py 一致）
# ======================

netEC = ContentEncoder()
netG = Generator()

netEC.load_parameters(jt.load(CONTENT_PATH))
netG.load_parameters(jt.load(GEN_PATH))

netEC.eval()
netG.eval()

# ======================
# 预处理
# ======================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])

def tensor_to_image(tensor):
    tensor = (tensor + 1) / 2
    tensor = tensor.clamp(0,1)
    img = tensor.numpy().transpose(1,2,0)
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img)

# ======================
# 读取输入图像
# ======================

files = os.listdir(DATA_PATH)[:NUM_IMAGES]

print("Generating images using inference pipeline...")

for i, f in enumerate(files):

    path = os.path.join(DATA_PATH, f)
    img = Image.open(path).convert("RGB")
    img = transform(img)
    img = jt.array(img.numpy()).unsqueeze(0)

    with jt.no_grad():
        content_feat = netEC(img)
        fake_img, _ = netG(content_feat, img)

    fake = tensor_to_image(fake_img[0])
    fake.save(os.path.join(SAVE_DIR, f"{i:04d}.png"))

    if i % 10 == 0:
        print(f"{i} images generated")

print("=================================")
print("100 images saved to generated_images/")
print("=================================")