import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import jittor as jt
import jittor.transform as transforms
import cv2
import math
import random
import jittor.nn as nn

# -------------------------- 可视化函数（适配Jittor张量） --------------------------
def visualize(img_arr):
    """
    可视化图像张量（Jittor版）
    输入：img_arr (Jittor张量, shape: [C, H, W])
    """
    img_np = img_arr.numpy().transpose(1, 2, 0)  # 仅修复：移除.cpu()
    img_np = (img_np + 1.0) * 127.5
    img_np = np.clip(img_np, 0, 255)
    img_np = img_np.astype(np.uint8)
    plt.imshow(img_np)
    plt.axis('off')

# -------------------------- 保存图像函数（适配Jittor张量） --------------------------
def save_image(img, filename):
    """
    保存图像张量（纯Jittor版，无PyTorch接口）
    输入：img (Jittor张量, shape: [C, H, W])
    """
    # Jittor张量转numpy（无需cpu()）
    tmp = img.numpy().transpose(1, 2, 0)  # 仅修复：移除.cpu()
    # 强制裁剪到[-1,1]（防止生成值溢出）
    tmp = np.clip(tmp, -1.0, 1.0)
    # 反归一化到[0,255]
    tmp = (tmp + 1.0) * 127.5
    tmp = np.clip(tmp, 0, 255)
    tmp = tmp.astype(np.uint8)
    # RGB转BGR（OpenCV默认）
    tmp = cv2.cvtColor(tmp, cv2.COLOR_RGB2BGR)
    # 保存
    cv2.imwrite(filename, tmp)
    print(f"📸 已保存图像：{filename}")

# -------------------------- 加载图像函数（最终适配Jittor 1.3.0） --------------------------
def load_image(filename):
    """
    加载图像并转换为Jittor张量（归一化到[-1,1]，添加batch维度）
    输入：filename (图像路径)
    输出：Jittor张量 (shape: [1, C, H, W])
    """
    transform = transforms.Compose([
        transforms.ToTensor(),  # Jittor 1.3.0 返回numpy数组 [C,H,W]
    ])
    img = Image.open(filename).convert('RGB')
    img = transform(img)  # numpy数组
    
    # 手动归一化 + 转Jittor张量 + 添加batch维度
    img = (img - 0.5) / 0.5  # 归一化到[-1,1]
    img = jt.array(img)      # numpy转Jittor张量
    return img.unsqueeze(dim=0)  # 添加batch维度

# -------------------------- 设置梯度函数（Jittor版） --------------------------
def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag

# -------------------------- 参数累积函数（Jittor版） --------------------------
def accumulate(model1, model2, decay=0.999):
    par1 = dict(model1.named_parameters())
    par2 = dict(model2.named_parameters())
    for k in par1.keys():
        par1[k].data = par1[k].data * decay + par2[k].data * (1 - decay)

# -------------------------- 对抗损失函数（Jittor版） --------------------------
def adv_loss(logits, target):
    assert target in [1, 0]
    targets = jt.full_like(logits, fill_value=target)
    loss = nn.binary_cross_entropy_with_logits(logits, targets)
    return loss

# -------------------------- R1正则化函数（Jittor 1.3.0版） --------------------------
def r1_reg(d_out, x_in):
    batch_size = x_in.shape[0]
    grad_dout = jt.grad(
        output=d_out.sum(),
        inputs=[x_in],
        create_graph=True,
        retain_graph=True
    )[0]
    grad_dout2 = grad_dout.pow(2)
    assert grad_dout2.shape == x_in.shape
    reg = 0.5 * grad_dout2.view(batch_size, -1).sum(1).mean(0)
    return reg

# -------------------------- 移动平均函数（Jittor 1.3.0版） --------------------------
def moving_average(model, model_test, beta=0.999):
    for param, param_test in zip(model.parameters(), model_test.parameters()):
        param_test.data = param.data * (1 - beta) + param_test.data * beta

# -------------------------- 分割预测函数（Jittor版） --------------------------
def divide_pred(pred):
    if type(pred) == list:
        fake = []
        real = []
        for p in pred:
            fake.append([tensor[:tensor.shape[0] // 2] for tensor in p])
            real.append([tensor[tensor.shape[0] // 2:] for tensor in p])
    else:
        fake = pred[:pred.shape[0] // 2]
        real = pred[pred.shape[0] // 2:]
    return fake, real