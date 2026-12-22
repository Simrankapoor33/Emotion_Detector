# Real-Time Emotion Detector

A small CNN (PyTorch) trained on FER-2013 to classify facial expressions into 7 emotions, with a webcam script (OpenCV) that finds a face, crops it, resizes it to 48x48 and predicts live.

## Tech Stack
Python, PyTorch, torchvision, OpenCV, scikit-learn, matplotlib

## Dataset
[FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013): 28,709 training and 7,178 test grayscale 48x48 faces in 7 classes (angry, disgust, fear, happy, neutral, sad, surprise). The dataset is not included in this repo. Download it and extract it so you have `fer2013/train/<emotion>/` and `fer2013/test/<emotion>/`.

## Model
3 convolutional blocks (32 -> 64 -> 128 channels, each with 2 conv layers, BatchNorm, ReLU, MaxPool, Dropout) followed by a 256-unit dense layer. About 1.5M parameters.

Training setup: Adam (lr 1e-3, halved when validation loss plateaus), 30 epochs, batch size 64, augmentation with random horizontal flip and rotation up to 10 degrees, trained on CPU. 10% of the training images were held out as a validation set and used to pick the best checkpoint. The test set was used once, at the end.

## Results

**Test accuracy: 61.1%** (macro F1 0.495, weighted F1 0.592). Human agreement on FER-2013 labels is often quoted at around 65%, so this is in a reasonable range for a small CNN.

| Emotion | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| happy | 0.849 | 0.862 | 0.855 | 1774 |
| surprise | 0.702 | 0.800 | 0.748 | 831 |
| neutral | 0.549 | 0.680 | 0.607 | 1233 |
| angry | 0.552 | 0.476 | 0.511 | 958 |
| sad | 0.442 | 0.570 | 0.498 | 1247 |
| fear | 0.397 | 0.181 | 0.248 | 1024 |
| disgust | 0.000 | 0.000 | 0.000 | 111 |

### Confusion matrix
![Confusion matrix](confusion_matrix.png)

What the matrix shows:
- **Happy (86%) and surprise (80%)** are recognised best. They have distinctive features (smile, open mouth).
- **Fear is the weakest of the large classes: only 18% recall.** It is most often predicted as sad (33%), then surprise (17%), neutral (15%) and angry (13%). The confusion is not symmetric: only 7% of sad faces are predicted as fear.
- **Disgust is never predicted** (0% recall). It has only 111 test images (and about 436 in training), and 68% of them were labelled angry by the model.
- **Neutral and sad are mixed in both directions** (19% of neutral predicted as sad, 23% of sad predicted as neutral).
- **Angry is often confused with sad** (23%) and neutral (14%).

### Training curves
![Training curves](training_curves.png)

Validation accuracy was still slowly rising at epoch 30 (best checkpoint: epoch 29, 62.1% validation accuracy), so the model has not fully converged. Training accuracy is lower than validation accuracy because the training images are augmented and dropout is active during training.

### What the network learns
First-layer filters:

![First layer filters](first_layer_filters.png)

Feature maps for one test face at early, middle and deep blocks:

![Feature maps](feature_maps.png)

## Run

```bash
pip install torch torchvision opencv-python matplotlib scikit-learn
python train_emotion.py      # trains, saves emotion_cnn.pth and all plots
python webcam_emotion.py     # live webcam demo, press q to quit
```

The trained weights (`emotion_cnn.pth`) are included, so `webcam_emotion.py` can be run without retraining.

Note: use OpenCV 4.x (`pip install "opencv-python<5"`). The webcam script uses the Haar cascade face detector (`cv2.CascadeClassifier`), which failed to load with OpenCV 5.1.0 in my setup.

## Limitations
- FER-2013 labels are noisy and the images are low resolution, which caps achievable accuracy.
- The classes are imbalanced (disgust has far fewer images than the others) and no class weighting or oversampling was used, which is why disgust is never predicted.
- Haar cascade face detection works best on frontal, well-lit faces and misses side views.
- Results are from a single training run and a single seed.

## Ideas to improve
- Class-weighted loss or oversampling for disgust and fear
- More epochs, or a deeper network / transfer learning
- A stronger face detector than Haar cascades
