#!/usr/bin/env python3
import collections
import collections
# -*- coding: utf-8 -*-
import torch
import jittor as jt
import sys
import os
import numpy as np

def convert_pytorch_tensor(pytorch_tensor):
    if isinstance(pytorch_tensor, torch.Tensor):
        return pytorch_tensor.cpu().numpy()
    return pytorch_tensor

def flatten_state_dict(state_dict, prefix='', sep='.'):
    flat_dict = {}
    for k, v in state_dict.items():
        new_key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, (dict, collections.OrderedDict)):
            flat_dict.update(flatten_state_dict(v, new_key, sep))
        else:
            flat_dict[new_key] = convert_pytorch_tensor(v)
    return flat_dict

def convert_pytorch_ckpt(pytorch_ckpt_path, jittor_ckpt_path, keys=None):
    if not os.path.exists(pytorch_ckpt_path):
        print(f"❌ 错误：权重文件不存在 {pytorch_ckpt_path}")
        return False
    
    print(f"📥 加载PyTorch权重：{pytorch_ckpt_path}")
    try:
        ckpt = torch.load(pytorch_ckpt_path, map_location=torch.device('cpu'))
    except Exception as e:
        print(f"❌ 加载失败：{e}")
        return False
    
    jittor_ckpt = {}
    if keys:
        for key in keys:
            if key in ckpt:
                print(f"🔑 提取权重键：{key}")
                flat_dict = flatten_state_dict(ckpt[key])
                for k, v in flat_dict.items():
                    k_clean = k.replace('module.', '')
                    jittor_ckpt[k_clean] = v
            else:
                print(f"⚠️  权重中未找到键：{key}")
    else:
        flat_dict = flatten_state_dict(ckpt)
        for k, v in flat_dict.items():
            k_clean = k.replace('module.', '')
            jittor_ckpt[k_clean] = v
    
    try:
        jt.save(jittor_ckpt, jittor_ckpt_path)
        print(f"✅ 转换完成：{jittor_ckpt_path}")
        print(f"📊 转换参数数量：{len(jittor_ckpt)}")
        return True
    except Exception as e:
        print(f"❌ 保存失败：{e}")
        return False

if __name__ == "__main__":
    jt.flags.use_cuda = False
    
    if len(sys.argv) < 3:
        print("="*50)
        print("PyTorch → Jittor 权重转换工具")
        print("="*50)
        print("用法: python pytorch2jittor.py <输入PT> <输出Jittor> [权重键]")
        print("示例: python pytorch2jittor.py ./checkpoint/content_encoder.pt ./checkpoint/content_encoder_jittor.pt")
        print("="*50)
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    keys = sys.argv[3:] if len(sys.argv) > 3 else None
    
    success = convert_pytorch_ckpt(input_path, output_path, keys)
    sys.exit(0 if success else 1)
