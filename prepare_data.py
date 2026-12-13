#author: Mya Barragan (CECS 456, Project Report)
#developed with assistance from Claude for brainstorming and debugging
#credits: PlantVillage dataset (Hughes & Salathe, 2015) via Kaggle (abdallahalidev/plantvillage-dataset); imagehash library for perceptual hashing; pandas for the split tables
#collects images, groups duplicates together, then splits whole groups into train/val/test so duplicates never cross splits.
import argparse
import os
import random
import imagehash
import pandas as pd

from collections import defaultdict
from PIL import Image
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="/content/data/plantvillage dataset/color")
#which crop's classes to use
parser.add_argument("--prefix", default="Tomato")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--train_frac", type=float, default=0.70)
parser.add_argument("--val_frac", type=float, default=0.15)
args = parser.parse_args()
random.seed(args.seed)

#pick the class folders that match the chosen crop
class_names = sorted(name for name in os.listdir(args.root) if name.startswith(args.prefix))
print("Selected classes:", class_names)

#list every image file as (file path, class name)
all_images = []
for cls in class_names:
    folder = os.path.join(args.root, cls)
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            all_images.append((os.path.join(folder, fname), cls))
print("Total images:", len(all_images))

#group images with exact perceptual hash
hash_groups = defaultdict(list)
for path, cls in tqdm(all_images, desc="hashing"):
    img_hash = str(imagehash.phash(Image.open(path).convert("RGB")))
    hash_groups[img_hash].append((path, cls))

#sort groups by class, drop groups whose copies carry different labels
groups_by_class = defaultdict(list)
num_dropped = 0
for group in hash_groups.values():
    labels_in_group = {cls for _, cls in group}
    #same image under two labels: ambiguous
    if len(labels_in_group) > 1:
        num_dropped += len(group)
        continue
    groups_by_class[group[0][1]].append(group)

num_dup_groups = sum(1 for g in hash_groups.values() if len(g) > 1)
print(f"Duplicate groups: {num_dup_groups}, dropped ambiguous: {num_dropped}")

#in each class, shuffle the groups and fill train, then val, then test
records = []
for cls, group_list in groups_by_class.items():
    random.shuffle(group_list)
    class_total = sum(len(g) for g in group_list)
    train_cut = args.train_frac * class_total
    val_cut = (args.train_frac + args.val_frac) * class_total

    running = 0
    for group in group_list:
        if running < train_cut:
            split_name = "train"
        elif running < val_cut:
            split_name = "val"
        else:
            split_name = "test"
        running += len(group)
        for path, _ in group:
            records.append((path, cls, split_name))

#save the split table and the per-class counts
table = pd.DataFrame(records, columns=["path", "label", "split"])
os.makedirs("results", exist_ok=True)
table.to_csv("splits.csv", index=False)

counts = pd.crosstab(table["label"], table["split"])[["train", "val", "test"]]
counts["total"] = counts.sum(axis=1)
counts.to_csv("results/class_counts.csv")
print(counts)
print(counts.sum())
