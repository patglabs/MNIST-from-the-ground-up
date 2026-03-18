// include base header
#include "stdio.h"
#include "math.h"
#include "stdlib.h"
/*
INFO: structure of the network for MNIST

- Input layer: 28x28 grayscale image, pixel values normalized to [0, 1]
- Convolutional layer: 16 filters, 3x3 kernel, stride 1, no padding -> output size 16x26x26
- MaxPooling layer: 2x2 window, stride 2 -> output size 16x13x13
- Fully connected layer: 128 neurons, each connected to 16*13*13 = 2704 inputs
- Output layer: 10 neurons for classification (softmax activation)

Activation functions:
- ReLU for all layers except output
- Softmax for output layer
*/

float input_layer[28][28];             // single-channel grayscale input
float convolutional_layer[16][26][26]; // 16 feature maps after conv
float maxpooling_layer[16][13][13];    // 16 feature maps after 2x2 maxpool    
float fully_connected_layer[128];      // 128 neurons
float output_layer[10];                // 10 classes for MNIST

// now for the weights and biases
float conv_weights[16][3][3];          // 16 filters of size 3
float conv_biases[16];                 // 16 biases for conv layer
float fc_weights[128][2704];           // weights for fully connected layer (128 neurons, each connected to 2704 inputs)
float fc_biases[128];                  // biases for fully connected layer
float output_weights[10][128];         // weights for output layer (10 neurons, each connected to 128 inputs)
float output_biases[10];                // biases for output layer

void load_mnist_images(const char *filename, unsigned char **images, int *num_images) {
    FILE *f = fopen(filename, "rb");
    if (!f) { perror("File open failed"); exit(1); }

    unsigned char header[16];
    fread(header, 1, 16, f);

    *num_images = (header[4] << 24) | (header[5] << 16) | (header[6] << 8) | header[7];
    int rows = (header[8] << 24) | (header[9] << 16) | (header[10] << 8) | header[11];
    int cols = (header[12] << 24) | (header[13] << 16) | (header[14] << 8) | header[15];

    *images = malloc(*num_images * rows * cols);
    fread(*images, 1, (*num_images) * rows * cols, f);
    fclose(f);
}

float relu(float x) {
    return x > 0 ? x : 0;
}

float softmax(float* input, int size, int index) {
    float sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += exp(input[i]);
    }
    return exp(input[index]) / sum;
}


int main() {
   

    return 0;
}

