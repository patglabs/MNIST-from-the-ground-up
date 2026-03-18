# converts .h5 to bin so our C code can read the weights and biases

import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('mnist_model.h5')

# --- 1. Conv2D Weights ---
conv_w, conv_b = model.layers[0].get_weights()
# Keras: (3, 3, 1, 16) -> (kernel_H, kernel_W, in_channels, filters)
# C target: [16][3][3]
conv_w = np.transpose(conv_w, (3, 0, 1, 2)).reshape(16, 3, 3) 

# --- 2. First Dense Layer ---
fc_w, fc_b = model.layers[3].get_weights()
# Keras: (2704, 128)
# C target: [128][2704]
# Because C's [13][13][16] naturally flattens to match Keras's 2704, 
# we ONLY need a simple 2D transpose here!
fc_w = np.transpose(fc_w, (1, 0))

# --- 3. Output Layer ---
out_w, out_b = model.layers[4].get_weights()
# Keras: (128, 10)
# C target: [10][128]
out_w = np.transpose(out_w, (1, 0))

# --- Write to Binary ---
with open('weights.bin', 'wb') as f:
    f.write(conv_w.astype('float32').tobytes())
    f.write(conv_b.astype('float32').tobytes())
    f.write(fc_w.astype('float32').tobytes())
    f.write(fc_b.astype('float32').tobytes())
    f.write(out_w.astype('float32').tobytes())
    f.write(out_b.astype('float32').tobytes())

print("Weights exported!")