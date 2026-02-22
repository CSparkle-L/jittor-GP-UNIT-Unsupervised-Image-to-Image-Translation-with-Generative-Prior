import os
import jittor as jt
import numpy as np
from glob import glob

from model.generator import Generator
from model.content_encoder import ContentEncoder


# ===================== 路径 =====================

CONTENT_PATH = "/root/jittor_paper_code/data/afhq/images512x512/test/dog/flickr_dog_000572.jpg"
STYLE_DIR = "/root/jittor_paper_code/data/afhq/images512x512/train/cat/"
OUTPUT_DIR = "/root/jittor_paper_code/generated_images"

GENERATOR_PATH = "./checkpoint/dog2cat_converted.pkl"
CONTENT_ENCODER_PATH = "./checkpoint/content_encoder_converted.pkl"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===================== 图像处理 =====================

def load_image(img_path, size=256):
    from PIL import Image

    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img).astype(np.float32)
    img_np = (img_np / 127.5) - 1.0
    img_np = img_np.transpose(2, 0, 1)
    img_np = np.expand_dims(img_np, 0)

    img_jt = jt.array(img_np)

    if img_jt.shape[2] != size:
        img_jt = jt.nn.interpolate(img_jt, size=size, mode='bilinear', align_corners=True)

    return img_jt


def save_image(img, path):
    from PIL import Image

    img_np = img.numpy()
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np + 1.0) * 127.5
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)


# ===================== 主程序 =====================

if __name__ == "__main__":

    jt.flags.use_cuda = jt.has_cuda

    print("🚀 初始化模型...")

    netEC = ContentEncoder()
    netG = Generator()

    netEC.load(CONTENT_ENCODER_PATH)
    ckpt = jt.load(GENERATOR_PATH)
    netG.load_parameters(ckpt['g_ema'])

    netEC.eval()
    netG.eval()

    print("✅ 模型加载完成")

    # 固定 content
    Ix = load_image(CONTENT_PATH)
    content_feature = netEC(Ix, get_feature=True)

    # 遍历所有 cat 图片（不管编号是否连续）
    style_paths = sorted(glob(os.path.join(STYLE_DIR, "*.jpg")))

    print(f"🎨 共找到 {len(style_paths)} 张 style 图")

    for idx, style_path in enumerate(style_paths):

        print(f"正在生成: {style_path}")

        Iy = load_image(style_path)

        I_yhat, _ = netG(content_feature, Iy)

        filename = os.path.basename(style_path)
        save_path = os.path.join(OUTPUT_DIR, f"generated_{filename}")

        save_image(I_yhat[0], save_path)

        print(f"✅ 已保存: {save_path}")

    print("🎉 批量生成完成")