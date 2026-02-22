import os
import jittor as jt
import jittor.nn as nn
import jittor.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import copy
import argparse
import math
from tqdm import tqdm

# 替换为Jittor版本的模型和工具
from model.generator import Generator
from model.discriminator import Discriminator
from model.content_encoder import ContentEncoder
from model.sampler import ICPTrainer
from model.vgg import VGGLoss
from model.arcface.id_loss import IDLoss

from util import load_image, visualize, adv_loss, r1_reg, divide_pred, moving_average
from dataset import create_unpaired_dataloader

# -------------------------- Jittor适配：设置随机种子（可选，用于复现） --------------------------
jt.flags.use_cuda = jt.has_cuda  # 自动使用CUDA（无则用CPU）
jt.seed(1234)
np.random.seed(1234)

class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Train Adversarial Image Translation of GP-UNIT (Jittor)")
        self.parser.add_argument("--task", type=str, help="task type, e.g. cat2dog")
        self.parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
        self.parser.add_argument("--iter", type=int, default=75000, help="iterations")
        self.parser.add_argument("--batch", type=int, default=16, help="batch size")
        self.parser.add_argument("--content_encoder_path", type=str, default='./checkpoint/content_encoder.pt', help="path to the saved content encoder")
        self.parser.add_argument("--identity_path", type=str, default='./checkpoint/model_ir_se50.pth', help="path to the identity model")
        self.parser.add_argument("--lambda_reconstruction", type=float, default=1.0, help="the weight of reconstruction loss")
        self.parser.add_argument("--lambda_content", type=float, default=1.0, help="the weight of content loss")
        self.parser.add_argument("--lambda_style", type=float, default=50.0, help="the weight of style loss")
        self.parser.add_argument("--lambda_mask", type=float, default=1.0, help="the weight of mask loss")
        self.parser.add_argument("--lambda_id", type=float, default=1.0, help="the weight of identity loss")
        self.parser.add_argument("--source_paths", type=str, nargs='+', help="the path to the training images in each source domain")
        self.parser.add_argument("--target_paths", type=str, nargs='+', help="the path to the training images in each target domain")
        self.parser.add_argument("--source_num", type=int, nargs='+', default=[0], help="the number of the training images in each source domain")
        self.parser.add_argument("--target_num", type=int, nargs='+', default=[0], help="the number of the training images in each target domain")
        self.parser.add_argument("--use_allskip", action="store_true", help="use dynamic skip connection to compute Lrec")
        self.parser.add_argument("--use_idloss", action="store_true", help="use identity loss")
        self.parser.add_argument("--not_flip_style", action="store_true", help="flip the style image to prevent learning pose of the style")
        self.parser.add_argument("--style_layer", type=int, default=4, help="the discriminator layer to extract style feature for Lsty")
        self.parser.add_argument("--save_every", type=int, default=5000, help="interval of saving a checkpoint")
        self.parser.add_argument("--save_begin", type=int, default=50000, help="when to start saving a checkpoint")
        self.parser.add_argument("--visualize_every", type=int, default=1000, help="interval of saving an intermediate result")
        self.parser.add_argument("--model_path", type=str, default='./checkpoint/', help="path to the saved models")  
        self.parser.add_argument("--mitigate_style_bias", action="store_true", help="mitigate style bias by use more rare styles when training sampler")  

    def parse(self):
        self.opt = self.parser.parse_args()
        if self.opt.source_num[0] == 0:
            self.opt.source_num = [int(1e8)] * len(self.opt.source_paths)
        if self.opt.target_num[0] == 0:
            self.opt.target_num = [int(1e8)] * len(self.opt.target_paths)        
        args = vars(self.opt)
        print('Load options')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt

# -------------------------- 适配：训练Sampler（替换PyTorch张量为Jittor） --------------------------
def train_sampler(args, target_dataloader, netG_ema, device):
    print('*'*20+' Training sampler network '+'*'*20)
    W = np.empty([0,256])

    print('Computing style codes...')
    for target_data in target_dataloader:
        target_y = target_data['source']  # Jittor张量无需to(device)
        with jt.no_grad():  # Jittor的无梯度模式
            styles = netG_ema.style_encoder(target_y)
            W = np.append(W, styles.numpy(), axis=0)  # Jittor张量转numpy
    W_ = W.copy()

    if args.mitigate_style_bias:
        tmp = abs(W - W.mean(axis=0, keepdims=True))
        ind = np.argsort(tmp.sum(axis=1))

        num = len(ind)
        for k in range(len(ind)//1000):
            num = max(num // 2, 1)
            W_ = np.append(W_, W[ind[-num:]], axis=0)

    print('Training sampler network...')                   

    sampler = ICPTrainer(W_, 128)
    # Jittor模型无需to(device)，自动适配
    sampler.train_icp(int(2000000/W_.shape[0]))

    print('*'*20+' Done '+'*'*20)
    return sampler

# -------------------------- 核心训练函数（适配Jittor语法） --------------------------
def train(args, dataloader, target_dataloader, netG, netD, optimizer_G, optimizer_D, netG_ema, 
          vgg_loss, id_loss=None):
    # Jittor无需device参数，自动适配CUDA/CPU
    pbar = tqdm(range(args.iter), initial=0, smoothing=0.01, ncols=130, dynamic_ncols=False)
    
    netG.train()
    netD.train()
    netG_ema.eval()
    iterator = iter(dataloader)
    for idx in pbar:
        try:
            data = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            data = next(iterator) 

        x, y = data['source'], data['target']
        # Jittor张量无需to(device)

        with jt.no_grad():  # Jittor的无梯度模式
            cfeat_x = netEC(x, get_feature=True)
            cfeat_y = netEC(y, get_feature=True)

        loss_dict = {}

        # flip style image to prevent learning pose of the style
        if args.not_flip_style or np.random.rand(1) < 0.5:
            y_ = y
        else:
            # Jittor张量的逆序（替换torch.arange的long()）
            y_ = y[:, :, :, jt.arange(y.size(3) - 1, -1, -1).int()]

        # translation
        yhat, masks = netG(cfeat_x, y_)
        # reconstruction
        ybar, _ = netG(cfeat_y, y_, useskip=args.use_allskip)

        # 拼接假样本和真样本（Jittor的concat）
        fake_and_real = jt.concat([yhat, y], dim=0)
        preds, sfeats = netD(fake_and_real, args.style_layer)
        fake_pred, real_pred = divide_pred(preds)
        Lgadv = adv_loss(fake_pred, 1)

        # 内容损失（Jittor的L1Loss）
        Lcon = F.l1_loss(netEC(yhat), cfeat_x[0]) * args.lambda_content

        fake_style, real_style = divide_pred(sfeats)
        Lsty = F.l1_loss(fake_style, real_style.detach()) * args.lambda_style

        # 掩码损失（Jittor的均值计算）
        Lmsk = jt.array(0.0)  # Jittor张量替代torch.tensor
        for mask in masks:
            Lmsk += jt.mean(mask) * args.lambda_mask

        # 重建损失（含VGG Loss）
        Lrec = (F.l1_loss(ybar, y) + vgg_loss(ybar, y)) * args.lambda_reconstruction

        # 身份损失
        Lid = jt.array(0.0)
        if args.use_idloss: 
            Lid = id_loss(yhat, y) * args.lambda_id

        # 记录损失
        loss_dict['g'] = Lgadv
        loss_dict['con'] = Lcon    
        loss_dict['sty'] = Lsty
        loss_dict['msk'] = Lmsk
        loss_dict['rec'] = Lrec
        if args.use_idloss:
            loss_dict['id'] = Lid

        # 生成器损失反向传播
        g_loss = Lgadv + Lcon + Lsty + Lmsk + Lrec + Lid
        optimizer_G.zero_grad()
        optimizer_G.step(g_loss)  # Jittor的optimizer.step需要传入loss

        # 判别器训练（无梯度生成假样本）
        with jt.no_grad():
            yhat, _ = netG(cfeat_x, y_)

        # 开启y的梯度（Jittor的requires_grad_）
        y.requires_grad_()
        fake_and_real = jt.concat([yhat.detach(), y], dim=0)
        preds, _ = netD(fake_and_real)
        fake_pred, real_pred = divide_pred(preds)    

        # 判别器对抗损失
        Ldadv = adv_loss(real_pred, 1) + adv_loss(fake_pred, 0)
        Lr1 = r1_reg(real_pred, y)  # 已适配Jittor的r1_reg

        d_loss = Ldadv + Lr1

        loss_dict['d'] = Ldadv
        loss_dict['r1'] = Lr1  

        # 判别器反向传播
        optimizer_D.zero_grad()
        optimizer_D.step(d_loss)  # Jittor的optimizer.step传入loss

        # 移动平均更新ema模型
        moving_average(netG, netG_ema, beta=0.999)

        # 打印损失
        message = ''
        for k, v in loss_dict.items():
            v = v.mean().float()
            message += 'L%s: %.3f ' % (k, v.numpy())  # Jittor张量转numpy打印
        pbar.set_description((message))

        # 保存模型（适配Jittor的权重保存）
        if ((idx+1) >= args.save_begin and (idx+1) % args.save_every == 0) or (idx+1) == args.iter:
            sampler = train_sampler(args, target_dataloader, netG_ema, None)
            # Jittor保存权重（转numpy后用np.savez，或用jt.save）
            save_dict = {
                "g_ema": netG_ema.state_dict(),  # Jittor模型的state_dict
                "sampler": sampler.icp.netT.state_dict()
            }
            # 方式1：用jt.save保存（推荐）
            jt.save(save_dict, f"%s/%s-%05d.pt"%(args.model_path, args.task, idx+1))
            # 方式2：若需兼容PyTorch，可转numpy后保存
            # save_dict_np = {k: v.numpy() for k, v in save_dict.items()}
            # np.savez(f"%s/%s-%05d.npz"%(args.model_path, args.task, idx+1), **save_dict_np)
            del sampler

        # 可视化结果（适配Jittor张量）
        if idx == 0 or (idx+1) % args.visualize_every == 0 or (idx+1) == args.iter:
            with jt.no_grad():
                yhat2, _ = netG_ema(cfeat_x, y_)

            viznum = min(args.batch, 8)
            # 拼接图像并自适应池化（Jittor的adaptive_avg_pool2d）
            sample = F.adaptive_avg_pool2d(jt.concat((x[0:viznum], y[0:viznum], 
                                                      yhat[0:viznum], yhat2[0:viznum]), dim=0), 128)
            # Jittor版保存图像（替换torchvision.utils.save_image）
            from util import save_image as jt_save_image
            # 拼接网格图
            grid = jt.contrib.grid_sample(sample, nrow=viznum, padding=2)
            # 反归一化并保存
            jt_save_image(grid, f"log/%s/%05d.jpg"%(args.task, (idx+1)))

if __name__ == "__main__":
    parser = TrainOptions()
    args = parser.parse()
    print('*'*98)
    
    # 创建日志目录
    if not os.path.exists(f"log/{args.task}/"):
        os.makedirs(f"log/{args.task}/")
    
    # -------------------------- 初始化模型（Jittor版） --------------------------
    # 加载内容编码器（适配PyTorch权重）
    netEC = ContentEncoder()
    # 加载PyTorch的content_encoder.pt权重（转换为Jittor张量）
    import torch
    ec_ckpt = torch.load(args.content_encoder_path, map_location='cpu')
    ec_state_dict = {}
    for k, v in ec_ckpt.items():
        ec_state_dict[k] = jt.array(v.numpy())
    netEC.load_parameters(ec_state_dict)  # Jittor的load_parameters
    # 冻结内容编码器
    for param in netEC.parameters():
        param.requires_grad = False

    # 初始化生成器、判别器
    netG = Generator()
    netG_ema = Generator()
    netD = Discriminator()

    # 初始化权重（需确保模型有init_weights方法，Jittor版）
    netG.init_weights('kaiming', 0.02)
    netD.init_weights('kaiming', 0.02)

    # 复制ema模型并冻结
    netG_ema = copy.deepcopy(netG)
    for param in netG_ema.parameters():
        param.requires_grad = False

    # -------------------------- 优化器（Jittor版） --------------------------
    # Jittor的Adam优化器（参数与PyTorch对齐）
    optimizer_D = jt.optim.Adam(netD.parameters(), lr=args.lr, betas=(0.0, 0.99), weight_decay=1e-4)
    optimizer_G = jt.optim.Adam(netG.parameters(), lr=args.lr, betas=(0.0, 0.99), weight_decay=1e-4)

    print('Create models successfully!')

    # -------------------------- 数据加载（需确保dataset是Jittor版） --------------------------
    dataloader = create_unpaired_dataloader(args.source_paths, args.target_paths, 
                                            args.source_num, args.target_num, args.batch)
    target_dataloader = create_unpaired_dataloader(args.target_paths, args.source_paths, 
                                            args.target_num, args.source_num, args.batch)

    print('Create dataloaders successfully!')

    # -------------------------- 损失函数（Jittor版） --------------------------
    vgg_loss = VGGLoss()
    # Jittor的模型无需to(device)
    if args.use_idloss:
        id_loss = IDLoss(args.identity_path).eval()  # 适配Jittor的IDLoss
    else:
        id_loss = None

    # -------------------------- 开始训练 --------------------------
    train(args, dataloader, target_dataloader, netG, netD, optimizer_G, optimizer_D, netG_ema, 
          vgg_loss, id_loss)