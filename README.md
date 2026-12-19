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
## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/ndianaakpan/Hair-Classifier.git
   cd Hair-Classifier
   ```

2. Download Figaro-1K and extract the `Figaro1k` folder into the project directory.

3. Install the required dependencies, including PyTorch and torchvision.

4. Open `resnet18_training.ipynb` in Jupyter Notebook or VS Code.

## Running the Project

Run the notebook cells in order:

1. Import libraries and configure the environment.
2. Prepare the dataset and load the labels.
3. Explore and preprocess the images.
4. Train and evaluate the baseline CNN.
5. Train and evaluate the pretrained ResNet18.
6. Compare the models using test accuracy, precision, recall, and macro-F1.

The provided `labels.csv` contains image paths, class labels, and train/validation/test assignments. To regenerate it, run `make_labels.py` after placing the dataset in the project directory.

## Model Checkpoint

The trained ResNet18 checkpoint (`resnet18_hair.pt`) is shared separately through Google Drive rather than stored in this repository.

Download the checkpoint and place it in the `models/` directory to use the trained model without retraining.

The `classes.json` file contains the mapping between numerical predictions and the four hair texture categories.

## Results

Both models are evaluated on the same held-out test set.

| Metric | Baseline CNN | ResNet18 |
|---|---:|---:|
| Test Accuracy | 50.00% | 86.67% |
| Macro Precision | 49.71% | 86.57% |
| Macro Recall | 50.00% | 86.67% |
| Macro-F1 | 49.24% | 86.46% |

ResNet18 substantially outperformed the baseline CNN, demonstrating the benefit of transfer learning for this classification task.

## Contributors

- Ndiana Akpan
- Faris Kassisieh
