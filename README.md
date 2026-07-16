
![Demo](demo.gif)

# AI Digit Classifier ✍️🔢

A desktop application that recognizes handwritten digits (0-9) using a
Deep Learning model. It's built on a CNN trained on the MNIST dataset
(99.1% accuracy) and connected to a simple PyQt5 GUI — draw a digit
with your mouse and instantly see the model's prediction along with a
confidence score for every digit from 0 to 9.

![Demo](assets/demo.gif)

## ✨ Features
- Interactive mouse drawing, like a tablet canvas
- Real-time prediction
- Confidence score displayed as progress bars for each digit
- High accuracy (99.1%) thanks to a CNN trained on MNIST

## Files

| File | Function |
|---|---|
| `train_model.py` | Trains a simple CNN on MNIST and saves it to `mnist_model.h5` |
| `mnist_gui.py` | PyQt5 interface: drawing canvas + Predict + confidence display |
| `requirements.txt` | Required libraries |

## Setup Steps

### 1) Install requirements
\```bash
pip install -r requirements.txt
\```

### 2) Train the model (one time only)
\```bash
python train_model.py
\```
This automatically does the following:
- Downloads the MNIST dataset (60,000 training images + 10,000 test images)
- Normalizes the values (divides by 255 so they're between 0 and 1)
- Builds a simple CNN: two Conv2D + MaxPooling layers, followed by a Dense layer
- Trains for 8 epochs
- Prints the model's accuracy on the test data (should be around 98-99%)
- Saves the model to `mnist_model.h5`

### 3) Run the interface
\```bash
python mnist_gui.py
\```
This opens a window with:
- **Left side**: a black canvas where you draw the digit with your mouse (like a tablet)
- **Clear Canvas button**: clears the drawing
- **Predict Digit button**: takes the drawing, resizes it to 28×28 pixels (the same size as MNIST images), and sends it to the model
- **Right side**: 10 bars, one for each digit 0-9, showing the model's confidence that the drawing is that digit

## How It Works in Detail

1. **Training**: The model learns from thousands of examples what
   each digit looks like (lines, curves, etc.) through Convolution
   layers that extract image features (edges, curves), followed by a
   Dense layer that makes the final decision.

2. **Drawing**: When you draw on the `DrawingCanvas`, every mouse
   movement draws a white line on a black background (exactly like
   the original MNIST image format).

3. **Preprocessing**: The most important step — the image you draw
   must be converted to the same format as the training data:
   - Resize to 28×28 pixels
   - Convert to grayscale
   - Normalize values between 0 and 1
   - Add an extra channel dimension so it becomes shaped `(1, 28, 28, 1)`
   If this step is wrong, the model will give wrong predictions even
   if it was trained well.

4. **Prediction**: `model.predict()` returns 10 numbers (probabilities)
   that sum to 1, each representing the model's confidence for a
   digit from 0-9. The interface takes these numbers and displays
   them as progress bars.

## Tips to Improve Accuracy

- Draw the digit as **large and centered** as possible (similar to
  how MNIST digits look)
- Increase the number of epochs for higher accuracy
- You could add Data Augmentation (slight rotation, shifting) to
  make the model better at recognizing your own handwriting style,
  which differs from the original MNIST data.
