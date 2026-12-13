# CECS 456 Project Report: PlantVillage Disease Classification
Custom CNN vs. fine-tuned ResNet18 on the 10 tomato classes of PlantVillage.
Individual project by Mya Barragan.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/myabarragan/cecs456-plantvillage/blob/main/run_colab.ipynb)

## Quick start (Colab)
1. Click the "Open in Colab" button above.
2. Runtime > Change runtime type > T4 GPU.
3. You need a free Kaggle account. Create an API token at kaggle.com > Settings > API and paste it when the notebook asks.
4. Run all cells. A full run takes about 45-60 minutes.

## Run manually
```
pip install -r requirements.txt
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p /content/data --unzip
python prepare_data.py                    # dedupe + 70/15/15 split -> splits.csv, results/class_counts.csv
python train.py --model cnn --epochs 12
python train.py --model resnet18 --epochs 8 --freeze_epochs 2
python evaluate.py --model cnn
python evaluate.py --model resnet18

# extra experiments
python train.py --model cnn --size 224 --epochs 12 --out results_cnn224
python evaluate.py --model cnn --size 224 --out results_cnn224
python train.py --model cnn --epochs 25 --out results_cnn_e25
python evaluate.py --model cnn --out results_cnn_e25
```
Set the `KAGGLE_API_TOKEN` environment variable first. If your data is in another folder, pass `--root` to `prepare_data.py`.
Seed 42, trained on a Colab T4 GPU. ResNet18 weights download automatically from torchvision.

## Data
PlantVillage (Hughes & Salathe, 2015) via Kaggle: `abdallahalidev/plantvillage-dataset` (CC-BY-NC-SA-4.0). Only the `color` folder and the 10 tomato classes are used. A Kaggle account is required to download it.

## Results (test set, 2,719 images)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| CNN (128px, 12 epochs) | 0.9334 | 0.9206 |
| CNN (224px, 12 epochs) | 0.9621 | 0.9497 |
| CNN (128px, 25 epochs) | 0.9673 | 0.9588 |
| ResNet18 (224px, fine-tuned) | 0.9908 | 0.9879 |

Figures, per-class reports, and top confusions are in `results/`, `results_cnn224/`, and `results_cnn_e25/`.

## Files
- `run_colab.ipynb`: the commands above as a ready-to-run notebook
- `common_setup.py`: transforms, dataset class, models, seeding
- `prepare_data.py`: groups duplicate images and creates the train/val/test split
- `train.py`: training and checkpoint saving
- `evaluate.py`: test-set metrics, confusion matrix, error examples

## Acknowledgements
- Dataset: PlantVillage (Hughes & Salathe, 2015), via Kaggle
- Pretrained model: ResNet18 ImageNet weights from torchvision (He et al., 2016)
- AI assistance: Claude (Anthropic) for brainstorming and debugging
