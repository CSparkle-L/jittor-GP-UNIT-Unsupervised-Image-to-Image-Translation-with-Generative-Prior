import tempfile
import numpy as np
import jittor as jt
import jittor.nn.functional as F
import jittor.transform as transforms
from PIL import Image
from cog import BasePredictor, Path, Input

from model.generator import Generator
from model.content_encoder import ContentEncoder
from model.sampler import ICPTrainer

# -------------------------- Jittor环境配置 --------------------------
jt.flags.use_cuda = jt.has_cuda  # 自动使用CUDA（无则用CPU）
jt.seed(233)  # 对应原代码的固定种子
np.random.seed(233)

TASKS = [
    "female2male",
    "male2female",
    "cat2dog",
    "dog2cat",
    "face2cat",
    "cat2face",
    "bird2dog",
    "dog2bird",
    "bird2car",
    "car2bird",
]


class Predictor(BasePredictor):
    def setup(self):
        # Jittor无需手动指定device，自动适配
        self.netEC = ContentEncoder()
        self.netEC.eval()
        self.netG = Generator()
        self.netG.eval()
        self.sampler = ICPTrainer(np.empty([0, 256]), 128)
        # Jittor模型无需提前to(device)

    def predict(
        self,
        task: str = Input(
            choices=TASKS,
            default="cat2dog",
            description="Choose style type.",
        ),
        content: Path = Input(
            description="Input content image, it will be resized to 256",
        ),
        style: Path = Input(
            default=None,
            description="Input style image, it will be resized to 256",
        ),
    ) -> Path:
        # -------------------------- 加载PyTorch权重并转换为Jittor格式 --------------------------
        # 加载ContentEncoder权重
        import torch  # 用于读取PyTorch权重文件
        ec_ckpt = torch.load(
            "checkpoint/content_encoder.pt",
            map_location='cpu'  # 先加载到CPU
        )
        # 转换权重为Jittor张量
        ec_state_dict = {}
        for k, v in ec_ckpt.items():
            ec_state_dict[k] = jt.array(v.numpy())
        self.netEC.load_parameters(ec_state_dict)  # Jittor加载权重

        # 加载任务对应的Generator和Sampler权重
        ckpt = torch.load(
            f"checkpoint/{task}.pt",
            map_location='cpu'
        )
        # 加载Generator的g_ema权重
        g_state_dict = {}
        for k, v in ckpt["g_ema"].items():
            g_state_dict[k] = jt.array(v.numpy())
        self.netG.load_parameters(g_state_dict)

        # 加载Sampler的权重
        sampler_state_dict = {}
        for k, v in ckpt["sampler"].items():
            sampler_state_dict[k] = jt.array(v.numpy())
        self.sampler.icp.netT.load_parameters(sampler_state_dict)

        print("Model successfully loaded!")

        # -------------------------- 图像加载与预处理 --------------------------
        Ix = F.interpolate(
            load_image(str(content)), size=256, mode="bilinear", align_corners=True
        )
        Iy = None
        if style is not None:
            Iy = F.interpolate(
                load_image(str(style)), size=256, mode="bilinear", align_corners=True
            )

        # -------------------------- 推理生成 --------------------------
        with jt.no_grad():  # Jittor的无梯度模式（对应torch.no_grad）
            content_feature = self.netEC(Ix, get_feature=True)  # Jittor无需to(device)
            
            if style is not None:
                I_yhat, _ = self.netG(content_feature, Iy)
            else:
                # 生成随机风格特征（Jittor张量）
                style_features = self.sampler.icp.netT(jt.randn(4, 128))
                # 重复内容特征（Jittor的repeat，对应torch.repeat）
                content_feature_rep = content_feature.repeat(4, 1, 1, 1)
                I_yhat, _ = self.netG(content_feature_rep, style_features, useZ=True)
                # Jittor拼接网格图（对应torchvision.utils.make_grid）
                I_yhat = jt.contrib.grid_sample(I_yhat, nrow=2, padding=0)

        # -------------------------- 保存输出图像 --------------------------
        out_path = Path(tempfile.mkdtemp()) / "output.png"
        # 原save_image已适配Jittor（来自之前转换的util.py），直接调用
        save_image(I_yhat[0], str(out_path))  # Jittor无需.cpu()
        return out_path


# -------------------------- Jittor版图像加载函数（替换原PyTorch版本） --------------------------
def load_image(filename):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # Jittor的ToTensor，输出[C,H,W]，值范围[0,1]
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # 归一化到[-1,1]
        ]
    )

    img = Image.open(filename).convert("RGB")
    img = transform(img)
    return img.unsqueeze(dim=0)  # Jittor张量添加batch维度，语法与PyTorch一致


# -------------------------- 兼容原util.py的save_image（若未导入则补充） --------------------------
# 若未导入转换后的util.py，可保留此函数（Jittor版）
def save_image(img, filename):
    tmp = img.numpy().transpose(1, 2, 0)  # [C,H,W] → [H,W,C]
    tmp = (tmp + 1.0) * 127.5
    tmp = tmp.astype(np.uint8)
    import cv2
    cv2.imwrite(filename, cv2.cvtColor(tmp, cv2.COLOR_RGB2BGR))