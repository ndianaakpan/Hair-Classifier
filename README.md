# Natural Hair Texture Classification

A computer vision project that classifies natural hair texture into four categories: **Straight, Wavy, Curly, and Kinky**.

We compare two image classification approaches:
- **Baseline CNN:** A convolutional neural network trained from scratch.
- **ResNet18:** An ImageNet-pretrained ResNet18 model fine-tuned for four-class hair texture classification.

## Dataset

We use the [Figaro-1K dataset](https://osf.io/jy3cd/overview), which contains images of different hairstyles.

We use 600 images across four categories:
- Straight
- Wavy
- Curly
- Kinky

The dataset is not included in this repository. Download Figaro-1K separately and place the extracted `Figaro1k` folder in the project root directory.

| Split | Images |
|---|---:|
| Training | 408 |
| Validation | 72 |
| Testing | 120 |
| **Total** | **600** |

## Repository Structure

```text
Hair-Classifier/
├── Figaro1k/                  # Download separately
├── models/
│   └── classes.json           # Class-to-index mapping
├── runs/                      # Training outputs and checkpoints
├── make_labels.py             # Generates dataset labels
├── dataset.py                 # Dataset loading and preprocessing
├── labels.csv                 # Image paths, labels, and splits
├── resnet18_training.ipynb     # Model training and evaluation
└── README.md
```
