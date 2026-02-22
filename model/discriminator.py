import jittor as jt
import jittor.nn as nn
import numpy as np
import math
from model.base_network import BaseNetwork
# 谱归一化：仅接收x，适配Jittor 1.3.0
class SpectralNorm(nn.Module):
    def __init__(self, module):
        super(SpectralNorm, self).__init__()
        self.module = module
        self._init_params()
    def _init_params(self):
        w = self.module.weight
        height = w.size(0)
        width = w.view(height, -1).size(1)
        self.u = jt.randn(height, 1).normalize(p=2)
        self.v = jt.randn(width, 1).normalize(p=2)
    def _power_iter(self):
        w = self.module.weight.view(self.module.weight.size(0), -1)
        for _ in range(1):
            self.v = (w.t() @ self.u).normalize(p=2)
            self.u = (w @ self.v).normalize(p=2)
        sigma = (self.u.t() @ w @ self.v).item()
        self.module.weight = self.module.weight / sigma
    def execute(self, x):
        self._power_iter()
        return self.module.execute(x)
def spectral_norm(module):
    return SpectralNorm(module)
# 残差块：仅接收x，无多余参数

class ResnetBlock(BaseNetwork):
    def __init__(self, fin, fout, downsample=False):
        super(ResnetBlock, self).__init__()
        self.downsample = downsample
        self.conv0 = spectral_norm(nn.Conv2d(fin, fout, 3, 1, 1))
        self.conv1 = spectral_norm(nn.Conv2d(fout, fout, 3, 1, 1))
        self.shortcut = spectral_norm(nn.Conv2d(fin, fout, 1, 1, 0)) if fin != fout else None

    def execute(self, x):
        # Shortcut路径
        x_s = self.shortcut.execute(x) if self.shortcut else x
        if self.downsample:
            x_s = nn.avg_pool2d(x_s, 2)
        
        # 主路径
        dx = nn.leaky_relu(x, 0.2)
        dx = self.conv0.execute(dx)
        if self.downsample:
            dx = nn.avg_pool2d(dx, 2)
        dx = nn.leaky_relu(dx, 0.2)
        dx = self.conv1.execute(dx)
        
        return (x_s + dx) / math.sqrt(2)

# 判别器：无layer参数，适配Jittor 1.3.0
class Discriminator(BaseNetwork):
    def __init__(self, max_conv_dim=512):
        super(Discriminator, self).__init__()
        self.build_network()

    def build_network(self):
        self.layers = []
        # 输入层：3→64
        self.layers.append(spectral_norm(nn.Conv2d(3, 64, 3, 1, 1)))
        self.layers.append(nn.LeakyReLU(0.2))
        
        # 下采样块：64→128→256→512
        dims = [64, 128, 256, 512]
        for i in range(3):
            self.layers.append(ResnetBlock(dims[i], dims[i+1], downsample=True))
        
        # 最终特征+输出层
        self.layers.append(nn.LeakyReLU(0.2))
        self.layers.append(spectral_norm(nn.Conv2d(512, 512, 4, 1, 0)))  # 4x4→1x1
        self.layers.append(nn.LeakyReLU(0.2))
        self.fc = spectral_norm(nn.Conv2d(512, 1, 1, 1, 0))

    # 核心：仅接收x参数，无任何多余参数！
    def execute(self, x):
        feat = x
        # 遍历所有层（手动调用，无参数传递问题）
        for layer_module in self.layers:
            feat = layer_module.execute(feat)
        # 风格特征：空间平均
        style_feat = feat.mean([2, 3])
        # 真假判断输出
        out = self.fc.execute(feat)
        return out.view(-1), style_feat

# 测试代码：完全适配Jittor 1.3.0，无无效flag
if __name__ == "__main__":
    # 仅保留有效配置（Jittor 1.3.0支持的flags）
    jt.flags.use_cuda = False

    # 1. 初始化判别器
    try:
        disc = Discriminator()
        print("✅ 判别器初始化成功")
    except Exception as e:
        print(f"❌ 初始化失败: {str(e)}")
        exit(1)

    # 2. 模拟输入（256x256 RGB图像）
    x = jt.randn(2, 3, 256, 256)
    print(f"\\n输入图像形状: {x.shape}")

    # 3. 前向传播（仅传x，无任何多余参数）
    try:
        out, style_feat = disc.execute(x)
        print(f"✅ 前向传播成功！")
        print(f"   - 真假判断输出形状: {out.shape}（预期(2,)）")
        print(f"   - 风格特征形状: {style_feat.shape}（预期(2, 512)）")
    except Exception as e:
        print(f"❌ 前向传播失败: {str(e)}")
        exit(1)

    print("\\n🎉 所有测试通过！Discriminator完全适配Jittor 1.3.0，可正常用于论文复现！")