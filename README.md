# CNN Architecture Benchmarking: VGG19 vs. DenseNet121

## Overview
This project engineers an end-to-end deep learning pipeline to comparatively evaluate the performance, efficiency, and architectural tradeoffs of two major Convolutional Neural Networks (CNNs): VGG19 and DenseNet121. The models were trained and tested on the Kaggle Cats and Dogs dataset (~25,000 images) for binary classification.

## Dataset
This project uses the Microsoft Kaggle Cats and Dogs Dataset. Due to file size constraints, the dataset is not included in this repository. 

**To run this notebook locally:**
1. Download the dataset from [Kaggle]([https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset]).
2. Extract the data into a folder named `dataset` (or update the file paths in the first cell of the notebook to match your local directory).
3. Run the notebook cells sequentially.

## Methodology & Architecture
* **Data Pipeline:** Implemented automated unzipping, directory structuring, and dynamic image loading/preprocessing using TensorFlow/Keras.
* **Transfer Learning:** Utilized pre-trained ImageNet weights for both VGG19 and DenseNet121 to accelerate convergence and improve feature extraction.
* **Custom Classification Heads:** Appended custom fully connected layers (Dense) to the base architectures to map the extracted features to the binary target classes.
* **Training & Optimization:** Managed the training loops from scratch and via transfer learning, tracking accuracy and validation loss across epochs.

## Key Findings & Architectural Insights
DenseNet121 significantly outperformed VGG19 in both from-scratch and pre-trained approaches. 
* **Metrics:** DenseNet121 achieved a superior **97.3% test accuracy** compared to VGG19's **88.9%**, while maintaining a significantly lower validation loss.
* **Architectural Advantage:** VGG19 is a sequential, parameter-heavy network. Information passes linearly through 19 layers, causing it to suffer from the **vanishing gradient problem** during weight updates. 
* **The DenseNet Solution:** DenseNet121 utilizes dense blocks where each layer is connected to every other layer. This architecture allows for maximum information and gradient flow, effectively mitigating the vanishing gradient problem and enabling aggressive feature reuse.

## Tech Stack
* **Framework:** TensorFlow / Keras
* **Language:** Python
* **Libraries:** Matplotlib, Pandas, NumPy, OS
