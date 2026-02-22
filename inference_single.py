import os
import jittor as jt
import numpy as np
import argparse
from model.generator import Generator
from model.content_encoder import ContentEncoder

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

class TestOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--content", type=str, required=True)
        self.parser.add_argument("--style", type=str, required=True)
        self.parser.add_argument("--output_path", type=str, default='./output/dog2cat/')
        self.parser.add_argument("--generator_path", type=str, default='./checkpoint/dog2cat_converted.pkl')
        self.parser.add_argument("--content_encoder_path", type=str, default='./checkpoint/content_encoder_converted.pkl')
    def parse(self):
        return self.parser.parse_args()
if __name__ == "__main__":
    jt.flags.use_cuda = jt.has_cuda
    args = TestOptions().parse()
    os.makedirs(args.output_path, exist_ok=True)
    # 初始化模型
    netEC = ContentEncoder()
    netG = Generator()
    # 加载权重
    netEC.load(args.content_encoder_path)
    ckpt = jt.load(args.generator_path)
    netG.load_parameters(ckpt['g_ema'])
    netEC.eval()
    netG.eval()
    # ================= 内容图 =================
    Ix = load_image(args.content)
    content_feature = netEC(Ix, get_feature=True)
    # ================= 风格图 =================
    Iy = load_image(args.style)
    I_yhat, _ = netG(content_feature, Iy)
    save_path = os.path.join(args.output_path, "result.jpg")
    save_image(I_yhat[0], save_path)
    print(" 已保存:", save_path)
    print(" 推理完成")
    