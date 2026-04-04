# run the inference code on the trained model to test if it works and generates the same output as the C implementation
# will let us draw visually the input in a little window

# run the inference code on the trained model to test if it works and generates the same output as the C implementation
# will let us draw visually the input in a little window

import tensorflow as tf
from tensorflow import keras
import numpy as np

# Optional: force CPU (remove this if you want GPU)
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Load the trained model
model = keras.models.load_model('mnist_model.h5')

# Load MNIST test data
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0
x_test = x_test[..., np.newaxis]  # add channel dimension

# Run inference on all test images
predictions = model.predict(x_test, batch_size=128)  # use batches to avoid memory issues
predicted_labels = np.argmax(predictions, axis=1)

# Compute test accuracy
accuracy = np.mean(predicted_labels == y_test)
print(f'Test accuracy on 10,000 images: {accuracy * 100:.2f}%')