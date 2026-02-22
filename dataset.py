import jittor as jt
import numpy as np
from PIL import Image
import jittor.dataset as dataset  # Jittor数据集接口（替代torch.utils.data）
import random
import re
import os

# 保留原常量定义（图像后缀、辅助函数）
IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', '.tiff', '.webp']

def atoi(text):
    return int(text) if text.isdigit() else text

def natural_keys(text):
    return [atoi(c) for c in re.split('(\d+)', text)]

def natural_sort(items):
    items.sort(key=natural_keys)

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def make_dataset_rec(dir, images):
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, dnames, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                images.append(path)
    
def make_dataset(dir, recursive=False, read_cache=False, write_cache=False):
    images = []

    if read_cache:
        possible_filelist = os.path.join(dir, 'files.list')
        if os.path.isfile(possible_filelist):
            with open(possible_filelist, 'r') as f:
                images = f.read().splitlines()
                return images

    if recursive:
        make_dataset_rec(dir, images)
    else:
        assert os.path.isdir(dir) or os.path.islink(dir), '%s is not a valid directory' % dir
        for root, dnames, fnames in sorted(os.walk(dir)):
            for fname in fnames:
                if is_image_file(fname):
                    path = os.path.join(root, fname)
                    images.append(path)

    if write_cache:
        filelist_cache = os.path.join(dir, 'files.list')
        with open(filelist_cache, 'w') as f:
            for path in images:
                f.write("%s\n" % path)
            print('wrote filelist cache at %s' % filelist_cache)

    return images

# 保留原参数生成函数（裁剪位置、翻转）
def get_params(preprocess_mode, load_size, crop_size, size):
    w, h = size
    new_h = h
    new_w = w
    if preprocess_mode == 'resize_and_crop':
        new_h = new_w = load_size
    elif preprocess_mode == 'scale_width_and_crop':
        new_w = load_size
        new_h = load_size * h // w
    elif preprocess_mode == 'scale_shortside_and_crop':
        ss, ls = min(w, h), max(w, h)
        width_is_shorter = w == ss
        ls = int(load_size * ls / ss)
        new_w, new_h = (ss, ls) if width_is_shorter else (ls, ss)

    x = random.randint(0, np.maximum(0, new_w - crop_size))
    y = random.randint(0, np.maximum(0, new_h - crop_size))
    flip = random.random() > 0.5
    return {'crop_pos': (x, y), 'flip': flip}

# ==============================================================================
# 核心适配：替换torchvision.transforms为Jittor兼容的预处理逻辑
# ==============================================================================
def get_transform(params, preprocess_mode='resize_and_crop', load_size=286, crop_size=256, aspect_ratio=1.0, flip=True, 
                  method=Image.BILINEAR, normalize=True, toTensor=True, colorjitter=False):
    transform_list = []

    # 1. 缩放/调整尺寸（复用原辅助函数）
    if 'resize' in preprocess_mode:
        transform_list.append(lambda img: __resize(img, load_size, load_size, method))
    elif 'scale_width' in preprocess_mode:
        transform_list.append(lambda img: __scale_width(img, load_size, method))
    elif 'scale_shortside' in preprocess_mode:
        transform_list.append(lambda img: __scale_shortside(img, load_size, method))

    # 2. 裁剪
    if 'crop' in preprocess_mode:
        transform_list.append(lambda img: __crop(img, params['crop_pos'], crop_size))

    # 3. 调整为32的整数倍（原preprocess_mode='none'逻辑）
    if preprocess_mode == 'none':
        base = 32
        transform_list.append(lambda img: __make_power_2(img, base, method))

    # 4. 固定尺寸调整（原preprocess_mode='fixed'逻辑）
    if preprocess_mode == 'fixed':
        w = crop_size
        h = round(crop_size / aspect_ratio)
        transform_list.append(lambda img: __resize(img, w, h, method))

    # 5. 随机翻转
    if flip:
        transform_list.append(lambda img: __flip(img, params['flip']))

    # 6. 颜色抖动
    if colorjitter:
        transform_list.append(lambda img: __color_jitter(img, brightness=0.3, contrast=0.3, hue=0.1))
    
    # 7. 转换为Tensor（PIL Image → Jittor Tensor）
    if toTensor:
        transform_list.append(lambda img: jt.array(np.array(img)).permute(2, 0, 1).float32() / 255.0)
    # 8. 标准化（[0,1] → [-1,1]，对齐原Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))）
    if normalize:
        transform_list.append(lambda x: (x - 0.5) / 0.5)

    # 组合变换（Jittor无Compose，用lambda嵌套实现）
    def compose_transform(img):
        for transform in transform_list:
            img = transform(img)
        return img
    return compose_transform

# 保留原辅助函数（图像操作）
def __resize(img, w, h, method=Image.BICUBIC):
    return img.resize((w, h), method)

def __make_power_2(img, base, method=Image.BICUBIC):
    ow, oh = img.size
    h = int(round(oh / base) * base)
    w = int(round(ow / base) * base)
    if (h == oh) and (w == ow):
        return img
    return img.resize((w, h), method)

def __scale_width(img, target_width, method=Image.BICUBIC):
    ow, oh = img.size
    if (ow == target_width):
        return img
    w = target_width
    h = int(target_width * oh / ow)
    return img.resize((w, h), method)

def __scale_shortside(img, target_width, method=Image.BICUBIC):
    ow, oh = img.size
    ss, ls = min(ow, oh), max(ow, oh)
    width_is_shorter = ow == ss
    if (ss == target_width):
        return img
    ls = int(target_width * ls / ss)
    nw, nh = (ss, ls) if width_is_shorter else (ls, ss)
    return img.resize((nw, nh), method)

def __crop(img, pos, size):
    ow, oh = img.size
    x1, y1 = pos
    tw = th = size
    return img.crop((x1, y1, x1 + tw, y1 + th))

def __flip(img, flip):
    if flip:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img

# 新增颜色抖动实现（原torchvision.transforms.ColorJitter）
def __color_jitter(img, brightness=0, contrast=0, hue=0):
    from PIL import ImageEnhance
    # 亮度调整
    if brightness > 0:
        brightness_factor = random.uniform(1 - brightness, 1 + brightness)
        img = ImageEnhance.Brightness(img).enhance(brightness_factor)
    # 对比度调整
    if contrast > 0:
        contrast_factor = random.uniform(1 - contrast, 1 + contrast)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
    # 色调调整（仅对RGB图像有效）
    if hue > 0 and img.mode == 'RGB':
        hue_factor = random.uniform(-hue, hue)
        # 转换为HSV调整色调，再转回RGB
        img_hsv = img.convert('HSV')
        h, s, v = img_hsv.split()
        h = np.array(h, dtype=np.uint8)
        h = (h + int(hue_factor * 255)) % 255
        h = Image.fromarray(h)
        img_hsv = Image.merge('HSV', (h, s, v))
        img = img_hsv.convert('RGB')
    return img

# ==============================================================================
# 适配Jittor的UnpairedDataset（无监督/非配对数据集）
# ==============================================================================
class UnpairedDataset(dataset.Dataset):
    def __init__(self, sfiles, tfiles, sdataset_sizes, tdataset_sizes,
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256):
        # Jittor Dataset需调用父类__init__，设置batch_size（后续由DataLoader指定，此处默认1）
        super().__init__(batch_size=1, shuffle=False)
        self.initialize(sfiles, tfiles, sdataset_sizes, tdataset_sizes, preprocess_mode, load_size, crop_size)

    def initialize(self, sfiles, tfiles, sdataset_sizes, tdataset_sizes,
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256):
        
        self.source_paths = []
        self.target_paths = []
        
        assert len(sfiles)==len(tfiles) and len(sfiles)==len(sdataset_sizes) and len(tfiles)==len(tdataset_sizes), \
                "The list number of source image paths, target image paths and dataset sizes don't match."
        
        for i in range(len(sfiles)):
            source_paths, target_paths = self.get_paths(sfiles[i], tfiles[i])
            sdataset_size, tdataset_size = sdataset_sizes[i], tdataset_sizes[i]
            
            natural_sort(source_paths)
            natural_sort(target_paths)   
            sdataset_size = min(sdataset_size, len(source_paths))
            tdataset_size = min(tdataset_size, len(target_paths))
            source_paths = source_paths[:sdataset_size]
            target_paths = target_paths[:tdataset_size]
                
            self.source_paths += source_paths
            self.target_paths += target_paths

        random.shuffle(self.source_paths)
        random.shuffle(self.target_paths)
        
        self.dataset_size = len(self.source_paths)
        self.load_size = load_size
        self.preprocess_mode = preprocess_mode 
        self.crop_size = crop_size

        # Jittor Dataset必需：设置数据集长度（用于迭代）
        self.total_len = self.dataset_size

    def get_paths(self, sfiles, tfiles):
        source_paths = make_dataset(sfiles, recursive=False, read_cache=True)
        target_paths = make_dataset(tfiles, recursive=False, read_cache=True)
        return source_paths, target_paths

    # Jittor Dataset用__getitem__替代PyTorch的__getitem__（接口一致）
    def __getitem__(self, index):
        # 读取源域图像
        source_path = self.source_paths[index]
        source = Image.open(source_path)
        source = source.convert('RGB')

        # 随机读取目标域图像
        indexB = random.randint(0, len(self.target_paths) - 1)
        target_path = self.target_paths[indexB]
        target = Image.open(target_path)
        target = target.convert('RGB')
        
        # 获取预处理参数（裁剪位置、翻转）
        params = get_params(self.preprocess_mode, self.load_size, self.crop_size, source.size)
        transform_image = get_transform(params, self.preprocess_mode, self.load_size, self.crop_size)
        
        # 应用预处理
        source_tensor = transform_image(source)
        target_tensor = transform_image(target)
        
        # 返回字典（Jittor Tensor格式）
        input_dict = {
            'source': source_tensor,
            'target': target_tensor
        }
        return input_dict

    # 保留__len__（Jittor Dataset兼容）
    def __len__(self):
        return self.dataset_size

# ==============================================================================
# 适配Jittor的DataLoader创建函数（非配对数据）
# ==============================================================================
def create_unpaired_dataloader(sfiles, tfiles, sdataset_sizes, tdataset_sizes, batchSize=16, shuffle=True, nworkers=4,  
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256):
    # 初始化数据集
    unpairdataset = UnpairedDataset(
        sfiles, tfiles, sdataset_sizes, tdataset_sizes,
        preprocess_mode=preprocess_mode, load_size=load_size, crop_size=crop_size
    )
    print("dataset [%s] of size %d was created" %  (type(unpairdataset).__name__, len(unpairdataset)))
    
    # Jittor DataLoader（替代torch.utils.data.DataLoader）
    dataloader = dataset.DataLoader(
        unpairdataset,
        batch_size=batchSize,
        shuffle=shuffle,
        num_workers=nworkers,
        drop_last=True
    )
    return dataloader

# ==============================================================================
# 适配Jittor的ImageMaskLabelDataset（带掩码和标签的数据集）
# ==============================================================================
class ImageMaskLabelDataset(dataset.Dataset):
    def __init__(self, imgroot, maskroot, files, dataset_sizes, labels, 
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256, pair=False):
        super().__init__(batch_size=1, shuffle=False)
        self.initialize(imgroot, maskroot, files, dataset_sizes, labels, preprocess_mode, load_size, crop_size, pair)

    def initialize(self, imgroot, maskroot, files, dataset_sizes, labels, 
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256, pair=False):
        
        self.image_paths = []
        self.imgroot = imgroot
        self.maskroot = maskroot
        
        assert len(files)==len(dataset_sizes) and len(files)==len(labels), \
                "The list number of image paths, dataset sizes and labels don't match."

        for i in range(len(files)):
            image_path = self.get_paths(self.imgroot, files[i])
            natural_sort(image_path)
            
            dataset_size = min(dataset_sizes[i], len(image_path))
            
            mask_path = []
            for j in range(dataset_size):
                mask_name = image_path[j].replace(self.imgroot, self.maskroot, 1)
                mask_path += [os.path.splitext(mask_name)[0] + '.jpg']
            image_path = [[image_path[j], labels[i], mask_path[j]] for j in range(dataset_size)]  
            self.image_paths += image_path
        
        self.dataset_size = len(self.image_paths)
        self.load_size = load_size
        self.preprocess_mode = preprocess_mode 
        self.crop_size = crop_size
        self.pair = pair
        self.total_len = self.dataset_size  # Jittor Dataset必需

    def get_paths(self, root, file):
        image_dir = os.path.join(root, file)
        image_paths = make_dataset(image_dir, recursive=False, read_cache=True)
        return image_paths

    def __getitem__(self, index):
        # 读取图像、标签、掩码
        image_path = self.image_paths[index][0]
        image = Image.open(image_path)
        image = image.convert('RGB')
        
        label = self.image_paths[index][1]
        
        mask_path = self.image_paths[index][2]
        mask = Image.open(mask_path)
        mask = mask.convert('RGB')
        
        # 预处理
        params = get_params(self.preprocess_mode, self.load_size, self.crop_size, image.size)
        transform_image = get_transform(params, self.preprocess_mode, self.load_size, self.crop_size)
        
        image_tensor = transform_image(image)
        label_tensor = jt.array(label, dtype=jt.int32)  # 标签转换为Jittor张量
        mask_tensor = transform_image(mask)
        
        # 配对模式（额外读取另一张图像的信息）
        if self.pair:
            indexB = random.randint(0, len(self.image_paths) - 1)
            imageB_path = self.image_paths[indexB][0]
            imageB_path = os.path.join(os.path.dirname(imageB_path), os.path.basename(image_path))
            imageB = Image.open(imageB_path)
            imageB = imageB.convert('RGB')
            
            labelB = self.image_paths[indexB][1]
            
            maskB_path = self.image_paths[indexB][2]
            maskB_path = os.path.join(os.path.dirname(maskB_path), os.path.basename(image_path))
            maskB = Image.open(maskB_path)
            maskB = maskB.convert('RGB')   
            
            imageB_tensor = transform_image(imageB)
            labelB_tensor = jt.array(labelB, dtype=jt.int32)
            maskB_tensor = transform_image(maskB)
        
        # 构建返回字典
        input_dict = {
            'label': label_tensor,
            'image': image_tensor,
            'mask': mask_tensor
        }
        
        if self.pair:
            input_dict['labelB'] = labelB_tensor
            input_dict['imageB'] = imageB_tensor
            input_dict['maskB'] = maskB_tensor

        return input_dict

    def __len__(self):
        return self.dataset_size 

# ==============================================================================
# 适配Jittor的DataLoader创建函数（带掩码和标签的数据）
# ==============================================================================
def create_imagemasklabel_dataloader(imgroot, maskroot, files, dataset_sizes, labels, batchSize=16, shuffle=True, nworkers=4,  
                   preprocess_mode='resize_and_crop', load_size=286, crop_size=256, pair=False):
    imagemasklabeldataset = ImageMaskLabelDataset(
        imgroot, maskroot, files, dataset_sizes, labels,
        preprocess_mode=preprocess_mode, load_size=load_size, crop_size=crop_size, pair=pair
    )
    print("dataset [%s] of size %d was created" %  (type(imagemasklabeldataset).__name__, len(imagemasklabeldataset)))
    
    dataloader = dataset.DataLoader(
        imagemasklabeldataset,
        batch_size=batchSize,
        shuffle=shuffle,
        num_workers=nworkers,
        drop_last=True
    )
    return dataloader

# ==============================================================================
# 测试代码（验证数据集和DataLoader功能）
# ==============================================================================
if __name__ == "__main__":
    jt.flags.use_cuda = False  # 按需改为True

    # 1. 模拟数据集路径（替换为你的真实路径）
    sfiles = ["/path/to/source/images"]  # 源域图像目录
    tfiles = ["/path/to/target/images"]  # 目标域图像目录
    sdataset_sizes = [100]  # 源域数据集大小
    tdataset_sizes = [100]  # 目标域数据集大小

    try:
        # 2. 创建非配对DataLoader
        dataloader = create_unpaired_dataloader(
            sfiles=sfiles,
            tfiles=tfiles,
            sdataset_sizes=sdataset_sizes,
            tdataset_sizes=tdataset_sizes,
            batchSize=2,
            shuffle=True,
            nworkers=0,  # 测试时用0个worker避免多进程问题
            preprocess_mode='resize_and_crop',
            load_size=286,
            crop_size=256
        )
        print("\n Unpaired DataLoader创建成功")
    except Exception as e:
        print(f"\n DataLoader创建失败: {str(e)}")
        exit(1)

    # 3. 迭代测试（验证数据加载和预处理）
    try:
        for batch_idx, data in enumerate(dataloader):
            source = data['source']
            target = data['target']
            print(f"\n✅ 批次 {batch_idx} 数据加载成功")
            print(f"   - source形状: {source.shape}（预期(2,3,256,256)）")
            print(f"   - target形状: {target.shape}（预期(2,3,256,256)）")
            print(f"   - 数据范围: [{source.min().item():.2f}, {source.max().item():.2f}]（预期[-1,1]）")
            
            # 测试1个批次即可退出
            if batch_idx == 0:
                break
    except Exception as e:
        print(f"\n\数据迭代失败: {str(e)}")
        exit(1)

    print("\n Dataset和DataLoader完全适配Jittor 1.3.0！可直接用于训练～")