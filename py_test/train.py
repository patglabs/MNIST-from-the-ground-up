# this will train a neural network that ill use to test architecture and generate a trained model so i can run in C vise versa without relying purely on what i built in C

import tensorflow as tf
from tensorflow import keras
import numpy as np

# architecture ( pasted from my C code, will be used to test the architecture and generate a test trained model for C implementation):

# INFO: structure of the network for MNIST

# - Input layer: 28x28 grayscale image, pixel values normalized to [0, 1]
# - Convolutional layer: 16 filters, 3x3 kernel, stride 1, no padding -> output size 16x26x26
# - MaxPooling layer: 2x2 window, stride 2 -> output size 16x13x13
# - Fully connected layer: 128 neurons, each connected to 16*13*13 = 2704 inputs
# - Output layer: 10 neurons for classification (softmax activation)
# 
# Activation functions:
# - ReLU for all layers except output
# - Softmax for output layer

# Build a simple neural network model according to the architecture described above

import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # force CPU only



# Make everything deterministic
tf.config.experimental.enable_op_determinism()
tf.random.set_seed(1)
np.random.seed(1)



# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

# Add channel dimension for Conv2D
x_train = x_train[..., np.newaxis]  # shape: (60000,28,28,1)
x_test  = x_test[..., np.newaxis]   # shape: (10000,28,28,1)

# Build the model
model = keras.Sequential([
    keras.layers.Input(shape=(28,28,1)),             # Input layer
    keras.layers.Conv2D(16, (3,3), activation='relu', padding='valid'),  # Conv layer  and this layer bcomes 16x26x26 because of no padding and kernel size 3
    keras.layers.MaxPooling2D((2,2)),               # MaxPooling 13x13 because of 2x2 pooling with stride 2
    keras.layers.Flatten(),                          # Flatten for Dense
    keras.layers.Dense(128, activation='relu'),      # Fully connected
    keras.layers.Dense(10, activation='softmax')    # Output
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(x_train, y_train, epochs=5, batch_size=32)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'Test accuracy: {test_acc}')

# Save trained model
model.save('mnist_model.h5')
