import os
import jittor as jt
import jittor.nn as F
import numpy as np
import argparse

from model.generator import Generator
from model.content_encoder import ContentEncoder
from model.sampler import ICPTrainer


# ===================== 图像读写 =====================

def load_image(img_path, size=256):
    from PIL import Image

    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img).astype(np.float32)
    img_np = (img_np / 127.5) - 1.0
    img_np = img_np.transpose(2, 0, 1)
    img_np = np.expand_dims(img_np, 0)

    img_jt = jt.array(img_np)

    if img_jt.shape[2] != size:
        img_jt = F.interpolate(img_jt, size=size, mode='bilinear', align_corners=True)

    return img_jt


def save_image(img, path):
    from PIL import Image

    img_np = img.numpy()
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np + 1.0) * 127.5
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)

def save_overview(content_img, generated_imgs, path):
    """
    content_img: [3,H,W]
    generated_imgs: [B,3,H,W]
    """

    content_np = content_img.numpy().transpose(1, 2, 0)
    content_np = (content_np + 1.0) * 127.5
    content_np = content_np.clip(0, 255).astype(np.uint8)

    gen_list = []
    for i in range(generated_imgs.shape[0]):
        img = generated_imgs[i].numpy().transpose(1, 2, 0)
        img = (img + 1.0) * 127.5
        img = img.clip(0, 255).astype(np.uint8)
        gen_list.append(img)

    # 横向拼接
    overview = np.concatenate([content_np] + gen_list, axis=1)

    from PIL import Image
    Image.fromarray(overview).save(path)

# ===================== 参数 =====================

class TestOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        self.parser.add_argument("--content", type=str, required=True)
        self.parser.add_argument("--style", type=str, default=None)
        self.parser.add_argument("--batch", type=int, default=6)
        self.parser.add_argument("--output_path", type=str, default='./output/dog2cat/')
        self.parser.add_argument("--generator_path", type=str, default='./checkpoint/dog2cat_converted.pkl')
        self.parser.add_argument("--content_encoder_path", type=str, default='./checkpoint/content_encoder_converted.pkl')
        self.parser.add_argument("--sampler_path", type=str, default='./checkpoint/dog2cat_converted.pkl')

    def parse(self):
        return self.parser.parse_args()


# ===================== 主函数 =====================

if __name__ == "__main__":

    jt.flags.use_cuda = jt.has_cuda

    args = TestOptions().parse()
    os.makedirs(args.output_path, exist_ok=True)

    print("🚀 初始化模型...")

    netEC = ContentEncoder()
    netG = Generator()

    netEC.load(args.content_encoder_path)
    ckpt = jt.load(args.generator_path)
    netG.load_parameters(ckpt['g_ema'])
    sampler = ICPTrainer(np.empty([0,256]), 128)
    sampler.icp.netT.load_parameters(ckpt['sampler'])

    # 🔥 加载 sampler
    sampler = ICPTrainer(np.empty([0,256]), 128)
    sampler.icp.netT.load_parameters(ckpt['sampler'])

    netEC.eval()
    netG.eval()
    sampler.icp.netT.eval()

    print("✅ 模型加载完成")

    # ================= 内容特征 =================
    Ix = load_image(args.content)
    content_feature = netEC(Ix, get_feature=True)

    # ================= Exemplar-guided =================
    if args.style is not None:

        print("🎨 Exemplar-guided translation")

        Iy = load_image(args.style)

        I_yhat, _ = netG(content_feature, Iy)

        save_path = os.path.join(args.output_path, "result.jpg")
        save_image(I_yhat[0], save_path)

        print("✅ 已保存:", save_path)

    # ================= Latent-guided =================
    else:

        print(f"🎲 Latent-guided translation 生成 {args.batch} 张")

        # 1️⃣ 随机采样 128 维
        z = jt.randn(args.batch, 128)

        # 2️⃣ 通过 sampler 映射到 style latent
        style_features = sampler.icp.netT(z)

        # 3️⃣ useZ=True
        I_yhat, _ = netG(content_feature, style_features, useZ=True)

        for i in range(args.batch):
            save_path = os.path.join(args.output_path, f"result_{i}.jpg")
            save_image(I_yhat[i], save_path)
            print("✅ 已保存:", save_path)
        # 保存 overview
        overview_path = os.path.join(args.output_path, "overview.jpg")
        save_overview(Ix[0], I_yhat, overview_path)
        print("🖼️ 已保存总览图:", overview_path)

    print("🎉 推理完成")