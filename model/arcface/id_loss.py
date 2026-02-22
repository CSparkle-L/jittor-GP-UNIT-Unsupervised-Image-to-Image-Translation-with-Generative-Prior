import jittor as jt
from jittor import nn

# 注意：这里要导入你之前转译后的 Backbone（来自arcface_jittor.py）
from model.arcface.arcface_jittor import Backbone


class IDLoss(nn.Module):
    def __init__(self, path):
        super(IDLoss, self).__init__()
        print('Loading ResNet ArcFace (Jittor version)')
        # 初始化Backbone，参数和PyTorch版本完全一致
        self.facenet = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode='ir_se')
        
        # Jittor加载预训练权重（替换torch.load）
        state_dict = jt.load(path)
        self.facenet.load_parameters(state_dict)
        
        # Jittor替换AdaptiveAvgPool2d
        self.pool = nn.AdaptiveAvgPool2d((256, 256))
        self.face_pool = nn.AdaptiveAvgPool2d((112, 112))
        
        # Jittor设置模型为eval模式
        self.facenet.eval()

    def extract_feats(self, x):
        # Jittor张量形状判断和PyTorch一致
        if x.shape[2] != 256:
            x = self.pool(x)
        # 人脸区域裁剪，索引操作和PyTorch完全一致
        x = x[:, :, 35:223, 32:220]  # Crop interesting region
        x = self.face_pool(x)
        x_feats = self.facenet(x)
        return x_feats

    def execute(self, y_hat, y):
        # Jittor中forward改为execute
        n_samples = y.shape[0]
        y_feats = self.extract_feats(y)  # 提取真实图像的特征
        y_hat_feats = self.extract_feats(y_hat)  # 提取生成图像的特征
        
        # Jittor中detach用stop_grad()替代
        y_feats = y_feats.stop_grad()
        
        loss = 0.0
        count = 0
        for i in range(n_samples):
            # Jittor中点积计算：dot → matmul（维度匹配时等价）
            diff_target = jt.matmul(y_hat_feats[i].unsqueeze(0), y_feats[i].unsqueeze(1))[0][0]
            loss += 1 - diff_target
            count += 1

        return loss / count