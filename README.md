# Chest X-Ray Classification with EfficientNetV2-M and K-Fold Cross-Validation

This project implements a deep learning model to classify chest X-ray images into three classes: **COVID**, **Normal**, and **Viral Pneumonia**. The solution utilizes the **EfficientNetV2-M** model as a backbone, a **5-fold cross-validation** strategy for robust training, and **Test Time Augmentation (TTA)** for improved inference performance.

## Project Overview

The core of this project is a Python-based Jupyter notebook that performs the following key steps:

1.  **Setup and Configuration**: Defines essential parameters such as data directories, model architecture (`efficientnet_v2_m`), image size (`384x384`), and training hyperparameters.
2.  **Data Augmentation**: Applies various transformations to the training data to increase its diversity and improve the model's generalization, including:
      * Resizing
      * Random horizontal flips
      * Random affine transformations (rotation, translation, shear)
      * Color jitter
3.  **Model Training**:
      * The EfficientNetV2-M model is loaded with pre-trained weights and fine-tuned for the 3-class classification task.
      * A **5-fold stratified cross-validation** approach is used to train five separate models, ensuring that each model is exposed to a different subset of the data for validation. This helps to reduce overfitting and provides a more reliable performance estimate.
      * The training loop for each fold runs for **25 epochs** using the **AdamW** optimizer and a **Cosine Annealing Warm Restarts** scheduler.
      * The best model for each fold is saved based on its validation accuracy.
4.  **Inference**:
      * For the final predictions on the test dataset, all five trained models are loaded.
      * **Test Time Augmentation (TTA)** is applied, where multiple augmented versions of each test image (original, flipped, affine transformed) are fed to the ensemble of models.
      * The final prediction is determined by averaging the outputs (probabilities) from all models and all augmentations, leading to a more stable and accurate result.

## Results

During the training process, the notebook logs the performance metrics for each epoch and fold, including training loss, training accuracy, validation loss, validation accuracy, and validation F1-score (macro).

The notebook also generates plots showing the loss, accuracy, and F1-score curves for the final fold, providing a visual representation of the model's training progress.

Finally, the project generates a `submission.csv` file with the predicted class labels for each image in the test dataset. A sample of this file is printed to the console:

```
          Id  Predicted
0  test_0001          1
1  test_0002          0
2  test_0003          0
3  test_0004          1
4  test_0005          1
```

## Dependencies

The following Python libraries are required to run this notebook:

  * `timm` (PyTorch Image Models)
  * `torch`
  * `torchvision`
  * `scikit-learn` (`sklearn`)
  * `pandas`
  * `numpy`
  * `matplotlib`
  * `Pillow` (`PIL`)
  * `tqdm`
