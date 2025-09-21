RNN Based Video/Gesture Classification
📌 Introduction

In this project, we are trying to solve the problem of video/gesture classification.
Instead of looking at just one image, we take a sequence of frames from a video and train a deep learning model to understand what action/gesture is happening.

The project was implemented in Google Colab using Python, TensorFlow/Keras, and other helper libraries.

🛠️ Steps in the Project
1. Dataset Preparation

We use a dataset that contains different video sequences stored in folders.

Each folder has multiple image frames (extracted from videos).

Two CSV files (train.csv and val.csv) store the mapping of which folder belongs to which class.

Example entry:

folder_name;some_info;label_index

2. Data Generator

Since videos are large, we cannot load everything into memory.

We created a data generator function that:

Reads frames from each video folder.

Samples a fixed number of frames (e.g., 30) evenly across the video.

Resizes each frame to a fixed size (e.g., 160×160).

Normalizes pixel values (0–255 → 0–1).

Performs augmentation (random shifts, cropping) to make the model robust.

This generator keeps feeding data to the model batch by batch during training.

3. Model Building

We explored two kinds of models:

(a) 3D CNN Model

Uses 3D Convolutions to extract spatial + temporal features directly from video frames.

Layers: Conv3D → ReLU → BatchNorm → MaxPooling → Dense layers → Softmax.

Good at capturing spatiotemporal patterns.

(b) RNN Model (planned / extended)

Extracts features from each frame (using CNN).

Passes the sequence of frame features into an RNN (LSTM/GRU) to capture temporal relationships.

Dense → Softmax at the end for classification.

4. Training Strategy

We used the ModelBuilder base class to handle initialization and training.

Training is done with:

ModelCheckpoint: saves best models.

ReduceLROnPlateau: reduces learning rate when stuck.

EarlyStopping: stops training if validation loss doesn’t improve.

Hyperparameters set:

Frames per video = 30

Batch size = 10

Epochs = 20 (can be adjusted)

5. Testing and Visualization

After training, we tested the generator on validation data.

Visualized frames after augmentation to confirm preprocessing works correctly.

Compared predictions with true labels to evaluate performance.

🎯 What We Achieved

Built a complete pipeline for video classification: data → preprocessing → model → training → evaluation.

Understood how RNNs and 3D CNNs can be used for temporal modeling.

Verified that generators and augmentation improve training efficiency.

🚀 Future Scope

Implement a full RNN model with LSTMs/GRUs for better temporal learning.

Try pretrained video models like C3D or I3D.

Collect a larger dataset for real-world gesture/action recognition.

Experiment with more augmentation (flipping, brightness, temporal shifts).

📚 Tools & Libraries Used

Python

TensorFlow / Keras

NumPy

OpenCV

ImageIO

scikit-image

Matplotlib

📄 Conclusion

This project demonstrates how to process video sequences for deep learning.
By building custom generators and experimenting with both 3D CNN and RNN architectures, we have shown how spatiotemporal information can be used to classify gestures/actions effectively.
