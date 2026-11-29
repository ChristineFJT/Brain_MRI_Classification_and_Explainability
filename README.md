
# Brain MRI Classification and Explainability

## Overview

This project explores the application of deep learning and Explainable Artificial Intelligence (XAI) in brain tumour classification using Magnetic Resonance Imaging (MRI).

A pretrained VGG16 model is developed to classify brain MRI images into four categories. Layer-wise Relevance Propagation (LRP) and Gradient-weighted Class Activation Mapping (Grad-CAM) are implemented to identify influential image regions and provide insights into the model's decision-making process.

The project focuses on both classification performance and model interpretability, particularly in understanding correct and incorrect predictions.

## Objectives

- Explore the characteristics and quality of brain MRI images.
- Develop a brain tumour classification model using transfer learning.
- Evaluate model performance using classification metrics.
- Implement LRP and Grad-CAM to explain individual predictions.
- Compare explanation methods across correct and incorrect predictions.
- Investigate model reliability and limitations in medical image classification.

## Dataset

The dataset is obtained from the [Brain Tumor Classification Dataset](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet).

It contains 3,264 brain MRI images across four categories.

| Class | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma tumour | 826 | 100 | 926 |
| Meningioma tumour | 822 | 115 | 937 |
| No tumour | 395 | 105 | 500 |
| Pituitary tumour | 827 | 74 | 901 |
| **Total** | **2,870** | **394** | **3,264** |

### Class Distribution

![Class Distribution](output/brain_mri/class_distribution.png)

### Sample MRI Images

![Sample MRI Images](output/brain_mri/sample_mri.png)

## Project Structure

```text
Brain_MRI_Classification_and_Explainability/
│
├── Brain_MRI_Classification_and_Explainability.ipynb
├── README.md
├── .gitignore
│
├── xai-series-master/
│   └── data/
│       └── brain_mri/
│           ├── Training/
│           └── Testing/
│
└── output/
    └── brain_mri/
        ├── case_0_lrp_gradcam.png
        ├── case_0_raw.npz
        ├── case_14_lrp_gradcam.png
        ├── case_14_raw.npz
        ├── case_register.csv
        ├── class_distribution.png
        ├── confusion_matrix.png
        ├── dataset_inventory.csv
        ├── image_metadata.csv
        ├── model_metrics.csv
        ├── sample_mri.png
        ├── training_history.csv
        └── vgg16_best.pt
```

The original dataset and trained model checkpoint are excluded from version control due to their file sizes.

## Methodology

### 1. Exploratory Data Analysis

Data exploration is performed to understand the dataset characteristics and identify potential quality issues before model training.

The analysis includes:

- Dataset inventory and class distribution
- Sample image visualisation
- Image dimensions and colour modes
- Pixel intensity distribution
- Constant-intensity image detection
- Duplicate image detection
- Duplicate detection across training and testing datasets

Repeated training images and training images matching the testing dataset are excluded to reduce data leakage.

### 2. Data Preprocessing

The following preprocessing steps are applied:

- Resize images to 224 × 224 pixels.
- Convert images into RGB tensors.
- Normalise images using ImageNet mean and standard deviation.
- Split the eligible training data into training and validation subsets.
- Preserve the original testing dataset for final evaluation.

### 3. Model Development

VGG16 is used as the classification model through transfer learning. The pretrained layers are frozen, and the final classification layer is replaced with a new layer containing four output classes.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | VGG16 |
| Pretrained weights | ImageNet |
| Input resolution | 224 × 224 |
| Input channels | RGB |
| Output classes | 4 |
| Training-validation split | 85:15 |
| Batch size | 16 |
| Epochs | 5 |
| Learning rate | 0.001 |
| Optimiser | Adam |
| Loss function | Cross-entropy |
| Random seed | 42 |

## Model Performance

### Training and Validation Results

| Epoch | Training Loss | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|
| 1 | 0.7396 | 80.59% | 80.91% |
| 2 | 0.5177 | 81.57% | 81.76% |
| 3 | 0.4882 | 80.10% | 81.12% |
| 4 | 0.4548 | 82.31% | 82.66% |
| 5 | 0.4575 | 83.29% | 84.25% |

### Test Performance

| Metric | Result |
|---|---:|
| Test images | 394 |
| Accuracy | 61.42% |
| Balanced accuracy | 61.26% |
| Macro-F1 score | 60.29% |

### Confusion Matrix

![Confusion Matrix](output/brain_mri/confusion_matrix.png)

Although the model achieved 83.29% validation accuracy, its accuracy decreased to 61.42% on the testing dataset. This difference indicates that the model has limited generalisation to unseen MRI images.

## Explainable Artificial Intelligence (XAI)

Two explanation methods are implemented to investigate the regions influencing individual model predictions.

### Layer-wise Relevance Propagation (LRP)

LRP explains a prediction by redistributing the selected class score backwards through the neural network towards the input pixels.

The resulting relevance map provides detailed information about the contribution of individual image regions to the model's prediction.

### Gradient-weighted Class Activation Mapping (Grad-CAM)

Grad-CAM uses gradients of the selected class score to weight convolutional feature maps.

The resulting heatmap highlights spatial regions that positively contribute to the prediction, providing a broader visual representation of the model's decision.

### Explanation Results

#### Case A: Correct Prediction

![Correct Prediction](output/brain_mri/case_0_lrp_gradcam.png)

#### Case B: Incorrect Prediction

![Incorrect Prediction](output/brain_mri/case_14_lrp_gradcam.png)

### Comparison of XAI Methods

| Characteristics | LRP | Grad-CAM |
|---|---|---|
| Explanation approach | Relevance redistribution | Gradient-based localisation |
| Spatial detail | Pixel-level | Region-level |
| Contribution | Positive and negative relevance | Positive class contributions |
| Visual appearance | Detailed relevance map | Smoother heatmap |
| Main purpose | Understanding individual feature contributions | Identifying influential spatial regions |

Both methods provide complementary insights into model behaviour. LRP offers finer spatial detail, while Grad-CAM provides a more accessible overview of influential image regions.

However, neither method independently confirms the actual tumour location or the correctness of a prediction.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/ChristineFJT/Brain_MRI_Classification_and_Explainability.git
cd Brain_MRI_Classification_and_Explainability
```

### 2. Install Dependencies

```bash
pip install torch torchvision captum numpy pandas matplotlib seaborn scikit-learn pillow jupyter
```

A CUDA-compatible PyTorch installation is recommended for GPU acceleration.

### 3. Download the Dataset

Download the dataset from the [original repository](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet).

Extract the ZIP file and place the Training and Testing folders under:

```text
xai-series-master/data/brain_mri/
```

### 4. Run the Project

Open the following file using Jupyter Notebook or Visual Studio Code:

```text
Brain_MRI_Classification_and_Explainability.ipynb
```

Execute the cells sequentially to perform data exploration, preprocessing, model training, evaluation and XAI visualisation.

All generated results are saved under:

```text
output/brain_mri/
```

## Technologies Used

- Python
- PyTorch
- Torchvision
- Captum
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Pillow
- Jupyter Notebook
- Visual Studio Code

## Limitations

- Limited model generalisation to the testing dataset.
- Duplicate images within the original testing dataset.
- Unequal class distributions.
- Lack of patient-level identifiers to verify data independence.
- Model probabilities have not been calibrated.
- XAI heatmaps have not been validated against expert tumour annotations.
- External clinical validation has not been performed.

The model is intended for research and experimental purposes and is not validated for clinical diagnosis.

## Future Improvements

- Fine-tune additional convolutional layers of VGG16.
- Explore alternative architectures such as ResNet, EfficientNet and Vision Transformer.
- Introduce data augmentation and class imbalance handling.
- Perform hyperparameter optimisation.
- Evaluate model probability calibration.
- Assess explanation faithfulness and stability quantitatively.
- Validate model performance using independent external datasets.
- Compare XAI heatmaps against expert-annotated tumour regions.

## References

- [Brain Tumor Classification Dataset](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet)
- [DeepFindr XAI Series](https://github.com/deepfindr/xai-series)
- [VGG: Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
- [Layer-wise Relevance Propagation (LRP)](https://doi.org/10.1371/journal.pone.0130140)
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391)
- [Captum Documentation](https://captum.ai/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## Author

**Foo Jing Tze**

[GitHub Profile](https://github.com/ChristineFJT)
