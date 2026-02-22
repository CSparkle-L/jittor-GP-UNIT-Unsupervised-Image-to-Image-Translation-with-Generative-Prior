import os
import shutil
import random

source_cat = "data/afhq/images512x512/train/cat"
source_dog = "data/afhq/images512x512/train/dog"

target = "fid_eval/real"
os.makedirs(target, exist_ok=True)

cat_imgs = os.listdir(source_cat)[:100]
dog_imgs = os.listdir(source_dog)[:100]

for i, img in enumerate(cat_imgs):
    shutil.copy(os.path.join(source_cat, img),
                os.path.join(target, f"cat_{i}.png"))

for i, img in enumerate(dog_imgs):
    shutil.copy(os.path.join(source_dog, img),
                os.path.join(target, f"dog_{i}.png"))

print("Real images copied.")