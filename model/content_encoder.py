import jittor as jt
from jittor import nn
import jittor.nn as nn
import numpy as np
from model.base_network import BaseNetwork, AdaptiveInstanceNorm

# -------------------------- 梯度反转层（兼容PyTorch的GradientReverseLayer） --------------------------
class GradReverse(jt.Function):
    def execute(self, x, lambd=1.0):
        self.lambd = lambd
        return x.clone()

    def grad(self, grad_output):
        return (grad_output * -self.lambd), None
def grad_reverse(x, lambd=1.0):
    return GradReverse()(x, lambd)

# -------------------------- 自适应实例归一化（AdaptiveInstanceNorm） --------------------------
class AdaptiveInstanceNorm(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.norm = nn.InstanceNorm2d(out_channel, affine=False)
        self.fc = nn.Linear(in_channel, out_channel * 2)
        # 修复Jittor初始化：替换PyTorch的zero_()
        self.fc.weight.data = np.zeros_like(self.fc.weight.data)
        self.fc.bias.data = np.zeros_like(self.fc.bias.data)

    def execute(self, x, s):
        s = s.reshape(s.shape[0], -1)

        h = self.fc(s)  # [B, 2C]
        h = h.unsqueeze(2).unsqueeze(3)  # [B, 2C, 1, 1]
        gamma, beta = jt.chunk(h, 2, dim=1)
        x = self.norm(x)
        x = x * (1 + gamma) + beta
        return x

# -------------------------- 卷积块（完整对应原PyTorch版，含spectral_norm） --------------------------
class Conv2dBlock(nn.Module):
    def __init__(self, fin, fout, kernel_size, padding, stride, 
                 param_free_norm_type='instance', activation='relu', 
                 padding_mode='reflect', use_spectral_norm=False):
        super().__init__()
        self.padding_mode = padding_mode
        self.padding = padding
        self.kernel_size = kernel_size
        
        # 卷积
        conv = nn.Conv2d(fin, fout, kernel_size=kernel_size, 
                         padding=0, stride=stride)
        if use_spectral_norm:
            conv = nn.utils.spectral_norm(conv)
        self.conv = conv

        # ====== InstanceNorm affine=False ======
        if param_free_norm_type == 'instance':
            self.norm = nn.InstanceNorm2d(fout, affine=False)
        elif param_free_norm_type == 'batch':
            self.norm = nn.BatchNorm2d(fout)
        elif param_free_norm_type == 'adain':
            self.norm = AdaptiveInstanceNorm(128, fout)
        elif param_free_norm_type == 'none':
            self.norm = None
        else:
            raise ValueError('Unsupported norm %s' % param_free_norm_type)
        # 激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2)
        elif activation == 'tanh':
            self.activation = nn.Tanh()            
        elif activation == 'none':
            self.activation = None
        else:
            raise ValueError('Unsupported activation %s' % activation)     
    def execute(self, x, s=None):
        if self.padding > 0 and self.padding_mode == 'reflect':
            x = nn.pad(x, [self.padding]*4, mode='reflect')
        
        x = self.conv(x)

        if isinstance(self.norm, AdaptiveInstanceNorm):
            x = self.norm(x, s)
        elif self.norm is not None:
            x = self.norm(x)
            if s is not None:
                mean, std = s
                x = x * std + mean

        if self.activation is not None:
            x = self.activation(x)
        return x


# -------------------------- 内容编码器（ContentEncoder） --------------------------
class ContentEncoder(nn.Module):    
    def __init__(self, nef=64, use_spectral_norm=False):
        super().__init__()
        self.nef = nef
        self.layer1 = nn.Sequential(
            Conv2dBlock(3, nef, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm), 
            Conv2dBlock(nef, nef, 3, 1, 2, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        )
        self.layer2 = nn.Sequential(
            Conv2dBlock(nef, nef, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm), 
            Conv2dBlock(nef, nef*2, 3, 1, 2, 'instance', 'lrelu', 'reflect', use_spectral_norm),
        )
        self.layer3 = nn.Sequential(
            Conv2dBlock(nef*2, nef*2, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm),
            Conv2dBlock(nef*2, nef*4, 3, 1, 2, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        )
        self.layer4 = nn.Sequential(
            Conv2dBlock(nef*4, nef*4, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm), 
            Conv2dBlock(nef*4, nef*8, 3, 1, 2, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        )
        self.layer5 = nn.Sequential(
            Conv2dBlock(nef*8, nef*8, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm), 
            Conv2dBlock(nef*8, nef*8, 3, 1, 2, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        )
        self.layer6 = nn.Sequential(
            Conv2dBlock(nef*8, nef*8, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm), 
            Conv2dBlock(nef*8, 1, 3, 1, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        )

    def execute(self, x, get_feature=False):
        if x.shape[2] != 256 or x.shape[3] != 256:
            x = nn.interpolate(x, size=(256, 256), mode='bilinear', align_corners=True)
        
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        c5 = self.layer5(c4)
        c6 = self.layer6(c5)
        
        if get_feature:
            return [c6, c5, c4, c3, c2, c1]
        return c6

# -------------------------- 风格编码器（StyleEncoder） --------------------------
class StyleEncoder(nn.Module):
    def __init__(self, nef=64, use_spectral_norm=False):
        super().__init__()
        self.nef = nef
        
        self.layer1 = Conv2dBlock(3, nef, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer2 = Conv2dBlock(nef, nef*2, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer3 = Conv2dBlock(nef*2, nef*4, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer4 = Conv2dBlock(nef*4, nef*8, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer5 = Conv2dBlock(nef*8, nef*8, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer6 = Conv2dBlock(nef*8, nef*8, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
    
    def getstyle(self, f):
        f_flat = f.reshape(f.shape[0], f.shape[1], -1)
        mean = jt.mean(f_flat, dim=2).unsqueeze(2).unsqueeze(3)
        std = jt.std(f_flat, dim=2).unsqueeze(2).unsqueeze(3)
        return [mean, std]
        
    def execute(self, x):
        out = []
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        f5 = self.layer5(f4)
        f6 = self.layer6(f5)
        
        out.append(self.getstyle(f1))
        out.append(self.getstyle(f2))
        out.append(self.getstyle(f3))
        out.append(self.getstyle(f4))
        out.append(self.getstyle(f5))
        out.append(self.getstyle(f6))
        return out
# -------------------------- 解码器（Decoder） --------------------------
class Decoder(nn.Module):
    def __init__(self, ndf=64, use_spectral_norm=False):
        super().__init__()
        self.ndf = ndf
        
        self.layer1 = nn.Sequential(
            Conv2dBlock(ndf*8, ndf*8, 3, 1, 1, 'adain', 'relu', 'reflect', use_spectral_norm),
            Conv2dBlock(ndf*8, ndf*8, 3, 1, 1, 'adain', 'relu', 'reflect', use_spectral_norm),
            Conv2dBlock(ndf*8, ndf*8, 3, 1, 1, 'adain', 'relu', 'reflect', use_spectral_norm)
        )
        self.layer2 = Conv2dBlock(ndf*8, ndf*8, 3, 1, 1, 'adain', 'relu', 'reflect', use_spectral_norm)
        self.layer3 = Conv2dBlock(ndf*8, ndf*8, 3, 1, 1, 'adain', 'relu', 'reflect', use_spectral_norm)
        self.layer4 = Conv2dBlock(ndf*8, ndf*4, 3, 1, 1, 'instance', 'relu', 'reflect', use_spectral_norm)
        self.layer5 = Conv2dBlock(ndf*4, ndf*2, 3, 1, 1, 'instance', 'relu', 'reflect', use_spectral_norm)
        self.layer6 = Conv2dBlock(ndf*2, ndf*1, 3, 1, 1, 'instance', 'relu', 'reflect', use_spectral_norm)
        self.layer7 = Conv2dBlock(ndf*1, 3, 3, 1, 1, 'none', 'tanh', 'reflect', use_spectral_norm)
        self.tomask = Conv2dBlock(ndf*8, 3, 3, 1, 1, 'none', 'tanh', 'reflect', use_spectral_norm)
        
        # 上采样
        self.up = lambda x: nn.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        
    def execute(self, x, s, y):
        f1 = x
        for conv in self.layer1:
            f1 = conv(f1, y)
        
        f2 = self.up(self.layer2(f1, y))
        tmp = self.layer3(f2, y)
        mask = self.tomask(tmp)
        
        f3 = self.up(tmp)
        f4 = self.up(self.layer4(f3, s[2]))
        f5 = self.up(self.layer5(f4, s[1]))
        f6 = self.up(self.layer6(f5, s[0]))
        
        out = self.layer7(f6)
        return out, mask

# -------------------------- 分类器（Classifer） --------------------------
class Classifer(nn.Module):
    def __init__(self, ncls=292, use_spectral_norm=False):
        super().__init__()
        self.fc3 = nn.Linear(ncls, ncls)
        self.layer1 = Conv2dBlock(1, 32, 3, 1, 2, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer2 = Conv2dBlock(32, 64, 3, 1, 1, 'none', 'lrelu', 'reflect', use_spectral_norm)
        self.layer3 = Conv2dBlock(64, ncls, 4, 0, 1, 'none', 'lrelu', 'reflect', use_spectral_norm)

    def execute(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.fc3(x.reshape(x.shape[0], -1))
        return x

# -------------------------- 自动编码器（AutoEncoder） --------------------------
class AutoEncoder(nn.Module):
    def __init__(self, nf=64, ncls=292, noise=0.2, use_spectral_norm=False):
        super().__init__()
        self.contentE = ContentEncoder(nf, use_spectral_norm)
        self.styleE = StyleEncoder(nf, use_spectral_norm)
        self.G = Decoder(nf, use_spectral_norm)
        self.C = Classifer(ncls, use_spectral_norm)
        
        self.so = 8
        self.fc = Conv2dBlock(1, nf*8, 1, 0, 1, 'instance', 'lrelu', 'reflect', use_spectral_norm)
        self.nf = nf
        self.embed = nn.Embedding(ncls, 128)
        self.noise = noise
        
    def execute(self, x, l, ratio=1.0):
        z, ccode, scode = self.encode(x, ratio)
        y = self.embed(l)
        xr, mask = self.decode(scode, y, z)
        return xr, ccode, mask
    
    def classify(self, ccode):
        if isinstance(ccode, list):
            x = jt.concat(ccode, dim=1)
        else:
            x = ccode
        x = grad_reverse(x, 1.0)
        out = self.C(x)
        return out
        
    def encode(self, x, ratio = 1.0):
        ccode = self.contentE(x)
        z = self.reparameterize(ccode)
        
        if np.random.rand(1) > ratio:
            # 图片反转
            x_rev = x[:, :, :, jt.arange(x.shape[3]-1, -1, -1)]
            scode = self.styleE(x_rev)
        else:
            scode = self.styleE(x)
        return z, ccode, scode
    
    def decode(self, scode, y, z=None):
        if z is None:
            z = jt.randn((scode[0][0].shape[0], self.so*self.so), dtype='float32')
        x = self.fc(z.reshape(-1, 1, self.so, self.so))
        out, mask = self.G(x, scode, y)
        return out, mask
    
    def reparameterize(self, ccode):
        return ccode + jt.randn_like(ccode) * self.noise