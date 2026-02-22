import jittor as jt
import jittor.nn as nn 
from jittor.nn import init
class BaseNetwork(nn.Module):
    def __init__(self):
        super(BaseNetwork, self).__init__()  # Jittor的Module初始化与PyTorch一致
    
    # 新增：BaseNetwork基础execute方法（Jittor 1.3.0必需，子类可重写）
    def execute(self, x):
        """默认前向传播实现，子类可自定义覆盖"""
        return x
        
    def print_network(self):
        if isinstance(self, list):
            self = self[0]
        num_params = 0
        for param in self.parameters():
            num_params += param.numel()  # numel()在Jittor中表示元素总数
        print('Network [%s] was created. Total number of parameters: %.1f million. '
              'Predicted model size: %.1f MB. '
              'To see the architecture, do print(network).'
              % (type(self).__name__, num_params / 1000000, 4.0 * num_params / 1000000))

    def init_weights(self, init_type='normal', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            # 处理InstanceNorm2d
            if classname.find('InstanceNorm2d') != -1:
                if hasattr(m, 'weight') and m.weight is not None:
                    init.normal_(m.weight, 1.0, gain)  # Jittor初始化接口与PyTorch一致
                if hasattr(m, 'bias') and m.bias is not None:
                    init.constant_(m.bias, 0.0)
            # 处理卷积层和线性层
            elif hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    init.normal_(m.weight, 0.0, gain)
                elif init_type == 'xavier':
                    init.xavier_normal_(m.weight, gain=gain)
                elif init_type == 'xavier_uniform':
                    init.xavier_uniform_(m.weight, gain=1.0)
                elif init_type == 'kaiming':
                    init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    init.orthogonal_(m.weight, gain=gain)
                elif init_type == 'none':  # 使用Jittor默认初始化
                    m.reset_parameters()
                else:
                    raise NotImplementedError(f'初始化方法 [{init_type}] 未实现')
                if hasattr(m, 'bias') and m.bias is not None:
                    init.constant_(m.bias, 0.0)

        self.apply(init_func)  # 递归应用初始化函数

        # 子模块递归初始化
        for m in self.children():
            if hasattr(m, 'init_weights'):
                m.init_weights(init_type, gain)
                
                
class AdaptiveInstanceNorm(BaseNetwork):
    def __init__(self, style_dim, in_channel):
        super(AdaptiveInstanceNorm, self).__init__()

        self.norm = nn.InstanceNorm2d(in_channel, affine=False)  # Jittor的InstanceNorm2d
        self.style = nn.Linear(style_dim, in_channel * 2)  # Jittor的Linear层

        # 初始化偏置：前in_channel个为1，后in_channel个为0
        self.style.bias.data[:in_channel] = 1.0
        self.style.bias.data[in_channel:] = 0.0

    def execute(self, input, style):  # 已正确实现Jittor的execute方法
        # 计算风格参数并扩展维度
        style = self.style.execute(style).unsqueeze(2).unsqueeze(3)
        gamma, beta = style.chunk(2, 1)  # chunk用法与PyTorch一致

        out = self.norm.execute(input)
        out = gamma * out + beta  # 自适应调整
        return out
