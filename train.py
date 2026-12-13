#author: Mya Barragan (CECS 456, Project Report)
#Dataset: PlantVillage (Hughes & Salathé, 2015), via Kaggle (abdallahalidev/plantvillage-dataset)
#Pretrained model: ResNet18 ImageNet weights from torchvision
#Credits: Claude was used for brainstorming and debugging
#trains the scratch CNN or the pretrained ResNet18 on the train split, checks the val split every epoch, and saves the checkpoint with the best validation accuracy
import argparse
import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common_setup import *

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["cnn", "resnet18"], required=True)
parser.add_argument("--epochs", type=int, default=10)
#train new head first
parser.add_argument("--freeze_epochs", type=int, default=2)
parser.add_argument("--batch_size", type=int, default=64)
#fine-tuning phase uses lr / 10
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default="results")
#smoke test: use only N images
parser.add_argument("--limit", type=int, default=0)
#0 = use the default size for the model
parser.add_argument("--size", type=int, default=0)
args = parser.parse_args()

fix_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

#load the split table and build the class to index map
table = pd.read_csv("splits.csv")
class_names = sorted(table["label"].unique())
label_map = {name: i for i, name in enumerate(class_names)}
with open(f"{args.out}/classes.json", "w") as f:
    json.dump(class_names, f)

#build the train and val data loaders
img_size = args.size or input_size(args.model)
train_table = table[table["split"] == "train"]
val_table = table[table["split"] == "val"]
if args.limit:
    train_table = train_table.sample(args.limit, random_state=0)
    val_table = val_table.sample(min(args.limit, len(val_table)), random_state=0)

def make_loader(rows, is_train):
    dataset = PlantDataset(rows, label_map, make_transforms(img_size, is_train))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=is_train,
                      num_workers=2, pin_memory=True)

train_loader = make_loader(train_table, True)
val_loader = make_loader(val_table, False)

#model, loss, and mixed-precision scaler
model = build_model(args.model, len(class_names)).to(device)
loss_fn = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

#freeze or unfreeze everything except the final layer "fc"
def set_backbone_trainable(trainable):
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable

#adamW optimizer over whichever parameters are currently trainable
def make_optimizer(lr):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

use_freezing = (args.model == "resnet18" and args.freeze_epochs > 0)
if use_freezing:
    #only the new output layer learns
    set_backbone_trainable(False)
optimizer = make_optimizer(args.lr)

#one pass over a loader; trains if is_train is True, otherwise only evaluates
def run_epoch(loader, is_train):
    model.train(is_train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device)
            with torch.autocast(device, enabled=(device == "cuda")):
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count

#training loop, keeping the checkpoint with the best validation accuracy
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
start = time.time()

for epoch in range(args.epochs):
    if use_freezing and epoch == args.freeze_epochs:
         #unfreeze everything
        set_backbone_trainable(True)
        #lower learning rate
        optimizer = make_optimizer(args.lr / 10)

    train_loss, train_acc = run_epoch(train_loader, True)
    val_loss, val_acc = run_epoch(val_loader, False)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), f"{args.out}/{args.model}_best.pth")

    print(f"epoch {epoch + 1}/{args.epochs}  "
          f"train loss {train_loss:.4f} acc {train_acc:.4f}  "
          f"val loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)

print(f"best val acc {best_val_acc:.4f}, time {time.time() - start:.0f}s")

#save the history and the learning-curve figure
with open(f"{args.out}/{args.model}_history.json", "w") as f:
    json.dump(history, f)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ["loss", "acc"]):
    ax.plot(history[f"train_{metric}"], label="train")
    ax.plot(history[f"val_{metric}"], label="val")
    ax.set_title(f"{args.model} {metric}")
    ax.set_xlabel("epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(f"{args.out}/{args.model}_curves.png", dpi=150)
