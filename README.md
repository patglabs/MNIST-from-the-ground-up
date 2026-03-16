# Neural Network from scratch

This is a little from-scratch network designed for the MNIST dataset implemented in C


## Running:

The current "main" is compiled for linux so if you are on windows you will need to recompile it and might have to modify the code.

## Info

structure of the network for MNIST:

- Input layer: 28x28 grayscale image, pixel values normalized to [0, 1]
- Convolutional layer: 16 filters, 3x3 kernel, stride 1, no padding -> output size 16x26x26
- MaxPooling layer: 2x2 window, stride 2 -> output size 16x13x13
- Fully connected layer: 128 neurons, each connected to 16*13*13 = 2704 inputs
- Output layer: 10 neurons for classification (softmax activation)

Activation functions:
- ReLU for all layers except output
- Softmax for output layer


The dataset was found here : https://github.com/sunsided/mnist