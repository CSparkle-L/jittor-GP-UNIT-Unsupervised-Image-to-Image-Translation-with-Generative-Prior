import jittor as jt
import jittor.nn as nn
from model.base_network import BaseNetwork, AdaptiveInstanceNorm
class AdaResnetBlock(BaseNetwork):
    def __init__(self, fin, fout, style_nc=256):
        super().__init__()
        self.learned_shortcut = (fin != fout)
        fmiddle = fout

        self.conv_0 = nn.Conv2d(fin, fmiddle, 3, padding=1)
        self.conv_1 = nn.Conv2d(fmiddle, fout, 3, padding=1)

        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(fin, fout, 1, bias=False)

        self.norm_0 = AdaptiveInstanceNorm(style_nc, fin)
        self.norm_1 = AdaptiveInstanceNorm(style_nc, fmiddle)

        if self.learned_shortcut:
            self.norm_s = AdaptiveInstanceNorm(style_nc, fin)

    def execute(self, x, style):
        x_s = self.shortcut(x, style)
        dx = self.conv_0(nn.leaky_relu(self.norm_0(x, style), 0.2))
        dx = self.conv_1(nn.leaky_relu(self.norm_1(dx, style), 0.2))
        return x_s + dx

    def shortcut(self, x, style):
        if self.learned_shortcut:
            return self.conv_s(self.norm_s(x, style))
        return x


class DynamicSkipLayer(BaseNetwork):
    def __init__(self, hidden_nc, feature_nc):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.trans = nn.Conv2d(hidden_nc, feature_nc, 3, padding=1)
        self.reset = nn.Conv2d(feature_nc * 2, feature_nc, 3, padding=1)
        self.mask = nn.Conv2d(feature_nc * 2, feature_nc, 3, padding=1)
        self.update = nn.Conv2d(feature_nc * 2, feature_nc, 3, padding=1)
        self.sigmoid = nn.Sigmoid()
    def execute(self, fdec, fenc, s):
        state = nn.leaky_relu(self.trans(self.up(s)), 0.2)
        reset_gate = self.sigmoid(
            self.reset(jt.concat([state, fenc], dim=1))
        )
        new_state = reset_gate * state
        mask = self.mask(jt.concat([state, fenc], dim=1))
        mask = jt.tanh(nn.relu(mask))
        new_fenc = self.update(
            jt.concat([new_state, fenc], dim=1)
        )
        output = (1 - mask) * fdec + mask * new_fenc
        return output, new_state, mask


class GeneratorLayer(BaseNetwork):
    def __init__(self, fin, fout, content_nc, style_nc,
                 usepost=False, useskip=False):
        super().__init__()

        self.reslayer = AdaResnetBlock(fin, fout, style_nc)

        self.postlayer = (
            AdaResnetBlock(fout, fout, style_nc)
            if usepost else None
        )
        self.rgblayer = nn.Conv2d(fout, 3, 7, padding=3)
        self.skiplayer = ( DynamicSkipLayer(content_nc, fout) if useskip else None)
    def execute(self, x, style, content=None, state=None):
        mask = None
        new_state = None
        x = self.reslayer(x, style)
        if self.postlayer is not None:
            x = self.postlayer(x, style)
        rgb = self.rgblayer(nn.leaky_relu(x, 0.2))
        if self.skiplayer is not None and content is not None and state is not None:
            x, new_state, mask = self.skiplayer(x, content, state)

        return x, rgb, new_state, mask
    
class StyleEncoder(BaseNetwork):
    def __init__(self,nef=64,enc_nlayers=5, mlp_nlayers=2, compress_nc=64,style_code_nc=256):
        super().__init__()
        sequence = []
        sequence.append(nn.Conv2d(3, nef, 7, padding=3))
        sequence.append(nn.ReLU())
        num_filters = nef
        for i in range(enc_nlayers):
            num_filters_prev = num_filters
            num_filters = min(num_filters * 2, style_code_nc)
            sequence.append(
                nn.Conv2d(num_filters_prev,num_filters,4,stride=2,padding=1))
            sequence.append(nn.ReLU())
        sequence.append(nn.AdaptiveAvgPool2d(1))
        self.model = nn.Sequential(*sequence)
        mlp = []
        mlp.append(nn.Linear(num_filters, compress_nc))
        mlp.append(nn.ReLU())

        for _ in range(mlp_nlayers):
            mlp.append(nn.Linear(compress_nc, num_filters))
            compress_nc = num_filters
            mlp.append(nn.ReLU())

        self.mlp = nn.Sequential(*mlp)

    def execute(self, x):
        x = self.model(x)
        x = x.reshape(x.shape[0], -1)
        x = self.mlp(x)
        return x


class Generator(BaseNetwork):
    def __init__(self,
                 content_nc=[1,1,512,256,128,64],
                 ngf=64):
        super().__init__()

        self.mlplayers = 2
        self.compress_nc = 64
        self.style_code_nc = 256

        self.style_encoder = StyleEncoder(
            enc_nlayers=5,
            mlp_nlayers=2,
            compress_nc=self.compress_nc,
            style_code_nc=self.style_code_nc
        )

        self.model = nn.ModuleList([
            GeneratorLayer(content_nc[0], 8*ngf, content_nc[0], self.style_code_nc, usepost=True),
            GeneratorLayer(8*ngf, 8*ngf, content_nc[1], self.style_code_nc, useskip=True),
            GeneratorLayer(8*ngf, 4*ngf, content_nc[2], self.style_code_nc, useskip=True),
            GeneratorLayer(4*ngf, 2*ngf, content_nc[3], self.style_code_nc),
            GeneratorLayer(2*ngf, 1*ngf, content_nc[4], self.style_code_nc),
            GeneratorLayer(1*ngf, 1*ngf, content_nc[5], self.style_code_nc),
        ])

        self.up = nn.Upsample(scale_factor=2)
    
    def execute(self, content, style,
                scale=5, useZ=False, useskip=True):

        masks = []

        if not useZ:
            style = self.style_encoder(style)

        # 第一层 state 使用 content[0]
        state = content[0] if useskip else None

        x, rgb, _, _ = self.model[0](content[0], style)

        if scale == 0:
            return jt.tanh(rgb), masks

        x = self.up(x)
        x, rgb, state, mask = self.model[1](x, style, content[2], state)

        if mask is not None:
            masks.append(mask)

        if scale == 1:
            return jt.tanh(rgb), masks

        x = self.up(x)
        x, rgb, state, mask = self.model[2](x, style, content[3], state)

        if mask is not None:
            masks.append(mask)

        if scale == 2:
            return jt.tanh(rgb), masks

        x = self.up(x)
        x, rgb, state, mask = self.model[3](x, style, content[4], state)

        if mask is not None:
            masks.append(mask)

        if scale == 3:
            return jt.tanh(rgb), masks

        x = self.up(x)
        x, rgb, state, mask = self.model[4](x, style, content[5], state)

        if mask is not None:
            masks.append(mask)

        if scale == 4:
            return jt.tanh(rgb), masks

        x = self.up(x)
        x, rgb, _, _ = self.model[5](x, style)

        return jt.tanh(rgb), masks
