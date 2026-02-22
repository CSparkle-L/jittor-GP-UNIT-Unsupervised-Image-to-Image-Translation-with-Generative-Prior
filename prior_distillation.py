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
from model.content_encoder import AutoEncoder
from model.vgg import VGGLoss
from dataset import create_imagemasklabel_dataloader, natural_sort

# -------------------------- Jittor环境配置 --------------------------
jt.flags.use_cuda = jt.has_cuda  # 自动使用CUDA（无则用CPU）
jt.seed(1234)  # 固定随机种子（复现用）
np.random.seed(1234)

class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Train Prior Distillation of GP-UNIT (Jittor)")
        self.parser.add_argument("--task", type=str, default='prior_distillation', help="task name")
        self.parser.add_argument("--lr", type=float, default=0.0002, help="learning rate")
        self.parser.add_argument("--iter", type=int, default=45000, help="iterations")
        self.parser.add_argument("--batch", type=int, default=16, help="batch size")
        self.parser.add_argument("--lambda_app_rec", type=float, default=1.0, help="the weight of appearance distant loss")
        self.parser.add_argument("--lambda_shape_rec", type=float, default=5.0, help="the weight of shape reconstruction loss")
        self.parser.add_argument("--lambda_reg", type=float, default=0.001, help="the weight of regularization loss")
        self.parser.add_argument("--lambda_class", type=float, default=1.0, help="the weight of classification loss")
        self.parser.add_argument("--lambda_feat_dist", type=float, default=1.0, help="the weight of feature distant loss")
        self.parser.add_argument("--lambda_shape_dist", type=float, default=5.0, help="the weight of shape distant loss")
        self.parser.add_argument("--paired_data_root", type=str, help="the path to the synImageNet291")
        self.parser.add_argument("--unpaired_data_root", type=str, help="the path to the ImageNet291 and CelebA-HQ")
        self.parser.add_argument("--paired_mask_root", type=str, help="the path to the synImageNet291_mask")
        self.parser.add_argument("--unpaired_mask_root", type=str, help="the path to the ImageNet291_mask and CelebA-HQ_mask")
        self.parser.add_argument("--save_every", type=int, default=5000, help="interval of saving a checkpoint")
        self.parser.add_argument("--save_begin", type=int, default=30000, help="when to start saving a checkpoint")
        self.parser.add_argument("--visualize_every", type=int, default=500, help="interval of saving an intermediate result")
        self.parser.add_argument("--model_path", type=str, default='./checkpoint/', help="path to the saved models")  

    def parse(self):
        self.opt = self.parser.parse_args()       
        args = vars(self.opt)
        print('Load options')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt

# -------------------------- 核心训练函数（Jittor适配） --------------------------
def train(args, udataloader, pdataloader, netAE, optimizer_AE, vgg_loss):
    # Jittor无需device参数，自动适配
    pbar = tqdm(range(args.iter), initial=0, smoothing=0.01, ncols=120, dynamic_ncols=False)

    netAE.train()
    piterator = iter(pdataloader)
    uiterator = iter(udataloader)
    for idx in pbar:
        # 加载配对数据
        try:
            pdata = next(piterator)
        except StopIteration:
            piterator = iter(pdataloader)
            pdata = next(piterator) 
        # 加载非配对数据
        try:
            udata = next(uiterator)
        except StopIteration:
            uiterator = iter(udataloader)
            udata = next(uiterator) 

        # 提取数据（Jittor张量无需to(device)）
        la, xa, lb, xb, ma, mb = pdata['label'], pdata['image'], pdata['labelB'], pdata['imageB'], pdata['mask'], pdata['maskB']
        l, x, m = udata['label'], udata['image'], udata['mask']
        
        # 插值掩码到16x16（Jittor的interpolate）
        m = F.interpolate(m, size=16, mode='bilinear')
        ma = F.interpolate(ma, size=16, mode='bilinear')
        mb = F.interpolate(mb, size=16, mode='bilinear')

        # 拼接所有数据
        imgs = jt.concat((x, xa, xb), dim=0)
        labels = jt.concat((l, la, lb), dim=0)
        masks = jt.concat((m, ma, mb), dim=0)

        loss_dict = {}

        # 编码（随机翻转，原逻辑保留）
        noisy_content_feat, content_feat, style_feat = netAE.encode(imgs, 0.5)
        label_feat = netAE.embed(labels)
        recon_imgs, recon_masks = netAE.decode(style_feat, label_feat, noisy_content_feat)

        # 交换xa和xb的内容特征用于翻译（原逻辑保留）
        style_feat2 = []
        for s in style_feat:
            style_feat2.append([s[0][args.batch:args.batch*3], s[1][args.batch:args.batch*3]])
        _, trans_masks = netAE.decode(
            style_feat2, 
            label_feat[args.batch:args.batch*3], 
            jt.concat((noisy_content_feat[args.batch*2:args.batch*3], noisy_content_feat[args.batch:args.batch*2]), dim=0)
        )

        # 分类预测
        pred = netAE.classify(content_feat)

        # 计算损失（Jittor的损失函数）
        # 外观重建损失（MSE + VGG Loss）
        Larec = (F.mse_loss(recon_imgs, imgs) + vgg_loss(recon_imgs, imgs)) * args.lambda_app_rec
        # 形状重建损失（L1 Loss）
        Lsrec = F.l1_loss(recon_masks, masks) * args.lambda_shape_rec
        # 特征距离损失
        Lfdist = F.l1_loss(content_feat[args.batch:args.batch*2], content_feat[args.batch*2:args.batch*3].detach()) * args.lambda_feat_dist
        # 形状距离损失
        Lsdist = F.l1_loss(trans_masks, masks[args.batch:args.batch*3]) * args.lambda_shape_dist
        # 正则化损失（L2范数 + 交叉熵分类损失）
        Lreg = (jt.norm(content_feat, p=2) * args.lambda_reg) + (F.cross_entropy(pred, labels) * args.lambda_class)

        # 记录损失
        loss_dict['arec'] = Larec
        loss_dict['srec'] = Lsrec
        loss_dict['fdist'] = Lfdist
        loss_dict['sdist'] = Lsdist
        loss_dict['reg'] = Lreg

        # 总损失
        ae_loss = Larec + Lsrec + Lfdist + Lsdist + Lreg

        # 反向传播（Jittor的优化器需要传入loss）
        optimizer_AE.zero_grad()
        optimizer_AE.step(ae_loss)

        # 打印损失
        message = ''
        for k, v in loss_dict.items():
            v = v.mean().float()
            message += 'L%s: %.3f ' % (k, v.numpy())  # Jittor张量转numpy打印
        pbar.set_description((message))

        # 保存模型（Jittor版权重保存）
        if ((idx+1) >= args.save_begin and (idx+1) % args.save_every == 0) or (idx+1) == args.iter:
            save_dict = {
                "ae_ema": netAE.state_dict(),
                "ae_optim": optimizer_AE.state_dict(),
            }
            # Jittor保存权重（推荐）
            jt.save(save_dict, f"%s/%s-%05d.pt"%(args.model_path, args.task, idx+1))
            # 单独保存内容编码器
            if (idx+1) == args.iter:
                jt.save(netAE.contentE.state_dict(), f"%s/content_encoder-%05d.pt"%(args.model_path, idx+1))

        # 可视化结果（Jittor适配）
        if idx == 0 or (idx+1) % args.visualize_every == 0 or (idx+1) == args.iter:
            viznum = min(args.batch, 4)
            # 插值掩码到256x256
            masks = F.interpolate(masks, size=256)
            recon_masks = F.interpolate(recon_masks, size=256)
            trans_masks = F.interpolate(trans_masks, size=256)

            # 拼接可视化样本
            sample = F.adaptive_avg_pool2d(
                jt.concat((
                    imgs[0:viznum], masks[0:viznum],
                    recon_imgs[0:viznum], recon_masks[0:viznum],
                    imgs[args.batch:args.batch+viznum], masks[args.batch:args.batch+viznum],
                    recon_imgs[args.batch:args.batch+viznum], recon_masks[args.batch:args.batch+viznum],
                    imgs[args.batch*2:args.batch*2+viznum], masks[args.batch*2:args.batch*2+viznum],
                    trans_masks[0:viznum], trans_masks[args.batch:args.batch+viznum]
                ), dim=0), 
                128
            )

            # Jittor版保存图像（替换torchvision.utils.save_image）
            from util import save_image as jt_save_image
            # 拼接网格图
            grid = jt.contrib.grid_sample(sample, nrow=viznum*2, padding=2)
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
    netAE = AutoEncoder()
    netAE.init_weights('kaiming', 0.02)  # 确保模型有Jittor版的init_weights方法

    # -------------------------- 优化器（Jittor版） --------------------------
    optimizer_AE = jt.optim.Adam(netAE.parameters(), lr=args.lr, betas=(0.9, 0.999))

    print('Create models successfully!')
    
    # -------------------------- 数据加载（Jittor版） --------------------------
    # 处理非配对数据
    ufiles = os.listdir(args.unpaired_data_root) 
    natural_sort(ufiles)
    udataset_sizes = [600] * len(ufiles)
    udataset_sizes[-1] = 29000  # for faces
    ulabels = list(range(len(ufiles)))

    # 处理配对数据
    pfiles = os.listdir(args.paired_data_root) 
    natural_sort(pfiles)
    pdataset_sizes = [600] * len(pfiles)
    plabels = list(range(len(pfiles)))    
    
    # 创建数据加载器（需确保dataset是Jittor版）
    udataloader = create_imagemasklabel_dataloader(
        args.unpaired_data_root, args.unpaired_mask_root, 
        ufiles, udataset_sizes, ulabels
    )
    pdataloader = create_imagemasklabel_dataloader(
        args.paired_data_root, args.paired_mask_root, 
        pfiles, pdataset_sizes, plabels, pair=True
    )

    print('Create dataloaders successfully!')
    
    # -------------------------- 损失函数（Jittor版） --------------------------
    vgg_loss = VGGLoss()  # 需确保VGGLoss是Jittor版

    # -------------------------- 开始训练 --------------------------
    train(args, udataloader, pdataloader, netAE, optimizer_AE, vgg_loss)