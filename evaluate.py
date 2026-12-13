#author: Mya Barragan (CECS 456, Project Report)
#dataset: PlantVillage (Hughes & Salathé, 2015), via Kaggle (abdallahalidev/plantvillage-dataset)
#developed with assistance from Claude for brainstorming and debugging
#metrics from scikit-learn (accuracy, macro-F1, confusion matrix); plots with matplotlib and seaborn
#scores a trained model on the held-out test split and saves the metrics, a per-class report, a confusion matrix, and a grid of misclassified images.
import argparse
import json
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from common_setup import *

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["cnn", "resnet18"], required=True)
parser.add_argument("--out", default="results")
#0 = use the default size for the model
parser.add_argument("--size", type=int, default=0)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

#load the class list saved by train.py and build the name to index map
with open(f"{args.out}/classes.json") as f:
    class_names = json.load(f)
label_map = {name: i for i, name in enumerate(class_names)}

#shortens for plot labels
def pretty(name):
    return name.replace("Tomato___", "").replace("_", " ")

pretty_names = [pretty(n) for n in class_names]

#load only the test rows
table = pd.read_csv("splits.csv")
test_table = table[table["split"] == "test"].reset_index(drop=True)
test_loader = DataLoader(
    PlantDataset(test_table, label_map, make_transforms(args.size or input_size(args.model), False)),
    batch_size=64,
    num_workers=2,
)

#rebuild the model and load the weights with the best validation score
model = build_model(args.model, len(class_names)).to(device)
model.load_state_dict(torch.load(f"{args.out}/{args.model}_best.pth", map_location=device))
model.eval()

#predict every test image
all_preds, all_true = [], []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        all_preds += outputs.argmax(1).cpu().tolist()
        all_true += labels.tolist()
all_preds = np.array(all_preds)
all_true = np.array(all_true)

#accuracy, macro-F1, and the per-class report
accuracy = accuracy_score(all_true, all_preds)
macro_f1 = f1_score(all_true, all_preds, average="macro")
print(f"{args.model}: test accuracy {accuracy:.4f}, macro-F1 {macro_f1:.4f}")

report = classification_report(all_true, all_preds, target_names=pretty_names, digits=3)
print(report)
with open(f"{args.out}/{args.model}_report.txt", "w") as f:
    f.write(report)
with open(f"{args.out}/{args.model}_metrics.json", "w") as f:
    json.dump({"accuracy": accuracy, "macro_f1": macro_f1, "n_test": len(all_true)}, f)

#normalized confusion matrix
matrix = confusion_matrix(all_true, all_preds, normalize="true")
plt.figure(figsize=(9, 7))
sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=pretty_names, yticklabels=pretty_names, annot_kws={"size": 7})
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"{args.model} normalized confusion matrix")
plt.tight_layout()
plt.savefig(f"{args.out}/{args.model}_confusion.png", dpi=150)
plt.close()

#show up to 8 randomly chosen misclassified images with true vs predicted labels
mistakes = [i for i in range(len(all_true)) if all_preds[i] != all_true[i]]
random.seed(0)
mistakes = random.sample(mistakes, min(8, len(mistakes)))

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, mistakes):
    ax.imshow(Image.open(test_table["path"][i]).convert("RGB"))
    ax.set_title(f"True: {pretty_names[all_true[i]]}\nPred: {pretty_names[all_preds[i]]}", fontsize=8)
plt.tight_layout()
plt.savefig(f"{args.out}/{args.model}_errors.png", dpi=150)

#most frequent mistakes
raw = confusion_matrix(all_true, all_preds)
np.fill_diagonal(raw, 0)
pairs = sorted(((raw[i, j], i, j) for i in range(len(raw)) for j in range(len(raw)) if raw[i, j] > 0), reverse=True)
with open(f"{args.out}/{args.model}_top_confusions.txt", "w") as f:
    for n, i, j in pairs[:5]:
        line = f"{pretty_names[i]} -> {pretty_names[j]}: {n}"
        print(line)
        f.write(line + "\n")
