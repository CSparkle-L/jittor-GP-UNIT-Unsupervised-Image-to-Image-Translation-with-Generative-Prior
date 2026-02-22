import os
print("当前工作目录:", os.getcwd())
import sys
import numpy as np
from PIL import Image
from tqdm import tqdm

# Jittor环境配置（可选，此脚本无需Jittor核心功能，仅确保环境兼容）
import jittor as jt
jt.flags.use_cuda = jt.has_cuda  # 不影响数据预处理，仅初始化Jittor环境

root = '/root/jittor_paper_code/imagenet/train/'
bbox_root = '/root/jittor_paper_code/imagenet/bbox_select_txt/'
save_root = 'ImageNet291/'
mapping_path = 'ImageNet_To_ImageNet291.txt'


if __name__ == "__main__":
    
    f = open(mapping_path, 'r')
    mappings = f.readlines()
    f.close()
    progress = 0
    for line in tqdm(mappings):
        if '.jpg' not in line:
            progress += 1
            print('%03d/291'%(progress))
            foldername = line[:-1]  # 去除换行符
            # 读取边界框文件
            bbox_file_path = os.path.join(bbox_root, f'{foldername}.bbox.txt')
            with open(bbox_file_path, 'r') as f:
                bbxlines = f.read().splitlines()
            bboxdict = {}
            for l in bbxlines:
                parts = l.split()
                img_key = parts[0]
                bbox_coords = parts[1:]
                bboxdict[img_key] = bbox_coords
            trymakedir = True
            continue
        
        # 分割图像名和保存名
        line_parts = line.strip().split()
        if len(line_parts) != 2:
            continue  # 跳过格式异常的行
        img_name, save_name = line_parts
        if trymakedir:
            # 创建训练和测试目录
            save_subdir = save_name.split('/')[1]
            train_dir = os.path.join(save_root, 'train', save_subdir)
            test_dir = os.path.join(save_root, 'test', save_subdir)
            os.makedirs(train_dir, exist_ok=True)
            os.makedirs(test_dir, exist_ok=True)
            trymakedir = False

        # 获取边界框坐标
        if img_name not in bboxdict:
            continue  # 跳过无边界框的图像
        bbox = bboxdict[img_name]
        # 转换为整数坐标
        x = round(float(bbox[0]))
        y = round(float(bbox[1]))
        w = round(float(bbox[2]))
        h = round(float(bbox[3]))

        # 读取图像
        img_path = os.path.join(root, foldername, img_name)
        try:
            imgpil = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"跳过无法读取的图像: {img_path}, 错误: {e}")
            continue
        img = np.array(imgpil)
        H, W, C = img.shape

        # 计算裁剪区域
        halfy = round(y + h / 2)
        halfx = round(x + w / 2)
        # 计算裁剪尺寸R
        R = min(min(max(max((h * w * 4 / 3.) ** 0.5, h), w), H), W)
        Rx = R if R >= w else min(R * 4 / 3, w)
        Ry = R if R >= h else min(R * 4 / 3, h)
        halfRx = round(Rx / 2)
        Rx = round(Rx)
        halfRy = round(Ry / 2)
        Ry = round(Ry)

        # 计算偏移量
        offsety = max(0, halfRy - halfy)
        if offsety == 0:
            offsety = min(H - halfy - halfRy, 0)
        offsetx = max(0, halfRx - halfx)
        if offsetx == 0:
            offsetx = min(W - halfx - halfRx, 0)

        # 计算裁剪坐标
        x_ = max(0, halfx - halfRx + offsetx)
        y_ = max(0, halfy - halfRy + offsety)
        x_end = min(x_ + Rx, W)
        y_end = min(y_ + Ry, H)

        # 裁剪图像
        subimg = img[y_:y_end, x_:x_end, :]
        # 跳过裁剪后为空的图像
        if subimg.size == 0:
            continue

        # 转换为PIL图像并调整尺寸
        try:
            subimgpil = Image.fromarray(subimg)
        except Exception as e:
            print(f"跳过无法转换的图像: {img_path}, 错误: {e}")
            continue
        # 调整为256x256
        subimgpil = subimgpil.resize((256, 256), Image.BILINEAR)
        # 保存图像
        save_path = os.path.join(save_root, save_name)
        # 确保保存目录存在（防止异常情况）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        subimgpil.save(save_path)