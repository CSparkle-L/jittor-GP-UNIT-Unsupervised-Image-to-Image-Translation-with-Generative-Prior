import jittor as jt
import jittor.nn as nn
from jittor import models  # Jittor内置预训练模型（对应torchvision.models）

# ==============================================================================
# 复现原PyTorch的VGG19（用于感知损失的特征提取）
# ==============================================================================
class VGG19(nn.Module):
    def __init__(self, requires_grad=False):
        super().__init__()
        # 加载预训练VGG19
        vgg_pretrained = models.vgg19(pretrained=True)
        vgg_pretrained_features = vgg_pretrained.features
        
        # 1. 定义原有的6个完整切片（与原PyTorch一致）
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5_full = nn.Sequential()  # 完整slice5（原slice5）
        self.slice6 = nn.Sequential()
        
        # 2. 按层索引划分切片
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 32):
            self.slice5_full.add_module(str(x), vgg_pretrained_features[x])  # 完整slice5
        for x in range(32, 36):
            self.slice6.add_module(str(x), vgg_pretrained_features[x])
        
        # 3. 核心修复：提前定义slice5[:-2]（取前30层，去掉最后2层）
        self.slice5_truncated = nn.Sequential()  # 切片后的slice5
        for x in range(len(self.slice5_full) - 2):  # 遍历前N-2层（N是slice5_full的总层数）
            self.slice5_truncated.add_module(
                str(x), 
                self.slice5_full[x]  # 复制slice5_full的前N-2层
            )
        
        # 冻结参数
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
        
        self.pool = nn.AdaptiveAvgPool2d(output_size=1)
        
        # 数据归一化参数
        self.mean = jt.array([0.485, 0.456, 0.406]).view(1, -1, 1, 1) * 2 - 1
        self.std = jt.array([0.229, 0.224, 0.225]).view(1, -1, 1, 1)
        if jt.flags.use_cuda:
            self.mean = self.mean.cuda()
            self.std = self.std.cuda()

    def execute(self, X):
        # 数据归一化
        X = (X - self.mean) / self.std
        
        # 提取特征（用提前定义的slice5_truncated替代动态切片）
        h_relu1 = self.slice1.execute(X)
        h_relu2 = self.slice2.execute(h_relu1)
        h_relu3 = self.slice3.execute(h_relu2)
        h_relu4 = self.slice4.execute(h_relu3)
        h_relu5 = self.slice5_truncated.execute(h_relu4)  # 直接调用预定义的切片层
        
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out

# ==============================================================================
# VGGLoss（无修改，沿用原逻辑）
# ==============================================================================
class VGGLoss(nn.Module):
    def __init__(self):
        super(VGGLoss, self).__init__()
        self.vgg = VGG19()
        if jt.flags.use_cuda:
            self.vgg = self.vgg.cuda()
        self.criterion = nn.L1Loss()
        self.weights = [0.3, 0.3, 0.3, 0.3, 0.3]

    def execute(self, x, y):
        x_vgg = self.vgg.execute(x)
        y_vgg = self.vgg.execute(y)
        loss = 0.0
        for i in range(len(x_vgg)):
            loss += self.weights[i] * self.criterion.execute(x_vgg[i], y_vgg[i].stop_grad())
        return loss

# ==============================================================================
# 测试代码（验证修复效果）
# ==============================================================================
if __name__ == "__main__":
    jt.flags.use_cuda = False  # 按需改为True（GPU）

    # 1. 初始化VGGLoss
    try:
        vgg_loss = VGGLoss()
        print("✅ VGGLoss初始化成功（预训练VGG19加载完成）")
    except Exception as e:
        print(f"❌ 初始化失败: {str(e)}")
        exit(1)

    # 2. 模拟输入
    try:
        x = jt.randn(2, 3, 256, 256)
        y = jt.randn(2, 3, 256, 256)
        if jt.flags.use_cuda:
            x = x.cuda()
            y = y.cuda()
        print(f"\n✅ 模拟输入成功：x.shape={x.shape}, y.shape={y.shape}")
    except Exception as e:
        print(f"❌ 输入模拟失败: {str(e)}")
        exit(1)

    # 3. 计算感知损失
    try:
        loss = vgg_loss.execute(x, y)
        print(f"✅ 感知损失计算成功！")
        print(f"   - 损失值: {loss.item():.6f}")
    except Exception as e:
        print(f"❌ 损失计算失败: {str(e)}")
        exit(1)

    print("\n🎉 VGGLoss复现完成！完全适配Jittor 1.3.0～")