#author: Mya Barragan (CECS 456, Project Report)
#developed with assistance from claude for brainstorming and debugging
#credits: PyTorch/torchvision (transforms, ResNet18 with ImageNet weights; He et al., 2016), ImageNet mean/std from the torchvision pretrained-model convention

#import necessary functions
import random
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms, models

#The average and standard deviation of the red, green, and blue pixel values in the ImageNet training images
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

#fixes the random seeds so results are repeatable across all given runs
def fix_seed(seed = 42):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False

#image preprocessing: random augmentation for training, plain resize for val/test
def make_transforms(img_size, is_train):
    if is_train:
        steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    else:
        steps = [transforms.Resize((img_size, img_size))]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


#loads one leaf image at a time
class PlantDataset(Dataset):
    def __init__(self, table, label_map, transform):
        self.files = list(table["path"])
        self.targets = [label_map[name] for name in table["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image = Image.open(self.files[idx]).convert("RGB")
        return self.transform(image), self.targets[idx]


#small from-scratch CNN
class LeafNet(nn.Module):
    def __init__(self, num_classes, channels=(32, 64, 128, 256)):
        super().__init__()
        layers = []
        in_ch = 3
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

#returns either the scratch CNN or an ImageNet-pretrained ResNet18 with a new output layer
def build_model(model_name, num_classes):
    if model_name == "cnn":
        return LeafNet(num_classes)
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net

#input resolution: smaller for the scratch CNN (faster), 224 for pretrained ResNet18
def input_size(model_name):
    return 128 if model_name == "cnn" else 224
