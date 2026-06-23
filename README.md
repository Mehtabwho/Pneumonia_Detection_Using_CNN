# Pneumonia Detection using Convolutional Neural Networks (CNN)

## Project Overview
This notebook demonstrates a machine learning pipeline for detecting pneumonia from chest X-ray images using a Convolutional Neural Network (CNN). The process involves data loading, preprocessing, model definition, training with data augmentation and class weighting, and comprehensive evaluation of the model's performance.

## Dataset
The project utilizes a dataset of chest X-ray images categorized into 'PNEUMONIA' and 'NORMAL'. The dataset is split into training, validation, and test sets. The `get_data` function loads images, converts them to grayscale, resizes them to 150x150 pixels, and assigns corresponding labels.

## Libraries Used
- `numpy`: For numerical operations.
- `pandas`: For data manipulation (though less prominent in this image-focused project).
- `matplotlib.pyplot`: For plotting and visualization.
- `seaborn`: For enhanced data visualizations.
- `keras` & `tensorflow.keras`: For building and training the deep learning model.
- `cv2` (OpenCV): For image processing tasks like reading and resizing images.
- `sklearn.model_selection`: For data splitting utilities (though manual splitting is used here).
- `sklearn.metrics`: For evaluating model performance (classification report, confusion matrix).
- `os`: For interacting with the operating system, like listing directories.

## Data Loading and Preprocessing
1.  **Mount Google Drive**: The notebook starts by mounting Google Drive to access the dataset.
2.  **Data Loading**: The `get_data` function reads images from specified directories (`/content/drive/MyDrive/NN_Lab/X-ray/train`, `test`, `val`).
3.  **Data Segregation**: Images and their labels are separated into `x_train`, `y_train`, `x_val`, `y_val`, `x_test`, `y_test` lists.
4.  **Normalization**: Pixel values of the images are normalized by dividing by 255, scaling them to the range \[0, 1\].
5.  **Reshaping**: Images are reshaped to the format `(number_of_images, img_height, img_width, channels)` suitable for CNN input (150, 150, 1 for grayscale images).
6.  **Class Weighting**: `class_weight.compute_class_weight` is used to calculate weights to handle potential class imbalance in the training data, assigning higher weights to underrepresented classes.
7.  **Data Augmentation**: `ImageDataGenerator` is employed to perform real-time data augmentation on the training set, including rotation, shifting, zooming, and horizontal flipping. This helps in regularizing the model and improving its generalization capability.

## Model Architecture
The CNN model is built using the Keras Sequential API:
-   **Convolutional Layers**: Multiple `Conv2D` layers with increasing filter counts (32, 64, 128, 256) and ReLU activation. Each is followed by `BatchNormalization` for stable training and `MaxPool2D` for down-sampling.
-   **Dropout Layers**: `Dropout` layers are strategically placed after some convolutional blocks and after the first dense layer to prevent overfitting.
-   **Flatten Layer**: Converts the 2D feature maps into a 1D vector.
-   **Dense Layers**: Two `Dense` layers, the first with 128 units and ReLU activation, and the final output layer with 1 unit and a sigmoid activation function for binary classification.

**Optimizer**: Adam optimizer with a learning rate of 0.0001.
**Loss Function**: `binary_crossentropy`, suitable for binary classification.
**Metrics**: `accuracy`.

## Training
The model is trained for 12 epochs using the augmented training data (`train_gen`) and validated on `val_gen`. `ReduceLROnPlateau` is used as a callback to reduce the learning rate when the validation accuracy stagnates, helping the model to converge more effectively.

## Evaluation
After training, the model's performance is evaluated on the test set:
-   **Loss and Accuracy**: The model's loss and accuracy on the test set are calculated.
-   **Predictions**: Predictions are generated for the test set.
-   **Classification Report**: A detailed classification report (`precision`, `recall`, `f1-score`) is provided, indicating the model's performance for each class ('Pneumonia', 'Normal').
-   **Confusion Matrix**: A heatmap of the confusion matrix visually represents the true positives, true negatives, false positives, and false negatives.

## Visualizations
-   **Training & Validation Curves**: Plots showing the training and validation accuracy and loss over epochs are generated to visualize model learning and identify overfitting/underfitting.
-   **Image Examples**: Examples of correctly and incorrectly predicted images from the test set are displayed, showing the model's performance on individual cases.
