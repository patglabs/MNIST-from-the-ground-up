// for the moment we just infer using the mnist_model.h5 we trained in python

// include base header
#include "stdio.h"
#include "math.h"
#include "stdlib.h"

// --- ACTIVATIONS (Now Channels-Last (remapped from channels first)) ---
float input_layer[28][28];             // (H, W) - Grayscale, so channel is implied
float convolutional_layer[26][26][16]; // (H, W, Channels)
float maxpooling_layer[13][13][16];    // (H, W, Channels)
float fully_connected_layer[128];      // 128 neurons
float output_layer[10];                // 10 classes

// --- WEIGHTS & BIASES (Kept optimized for C loops) ---
float conv_weights[16][3][3];          // [filters][H][W] 
float conv_biases[16];                 
float fc_weights[128][2704];           // [neurons][inputs] 
float fc_biases[128];                  
float output_weights[10][128];         // [neurons][inputs]
float output_biases[10];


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

void load_mnist_labels(const char *filename, unsigned char **labels, int *num_labels) {
    FILE *f = fopen(filename, "rb");
    if (!f) { perror("File open failed"); exit(1); }

    unsigned char header[8];
    fread(header, 1, 8, f);

    // The first 4 bytes are the magic number (we can ignore it for now)
    // Bytes 4-7 contain the number of items
    *num_labels = (header[4] << 24) | (header[5] << 16) | (header[6] << 8) | header[7];

    // Allocate memory: 1 byte per label
    *labels = malloc(*num_labels);
    fread(*labels, 1, *num_labels, f);
    
    fclose(f);
}


int main() {
    unsigned char *test_images = NULL;
    int num_test_images = 0;
    
    unsigned char *test_labels = NULL;
    int num_test_labels = 0;

    // Load both files (adjust relative paths as needed)
    load_mnist_images("../t10k-images.idx3-ubyte", &test_images, &num_test_images);
    load_mnist_labels("../t10k-labels.idx1-ubyte", &test_labels, &num_test_labels);

    printf("Loaded %d images and %d labels.\n", num_test_images, num_test_labels);

    // Let's test the 5th image (index 4)
    int target_index = 4;
    
    // 1. Load the 5th image into the global input_layer (using the function from before)
    load_image_to_input_layer(test_images, target_index);
    
    // 2. Grab the actual label for that image
    unsigned char correct_answer = test_labels[target_index];
    
    printf("Image %d loaded. The correct answer is: %d\n", target_index, correct_answer);

    // Free memory when done
    free(test_images);
    free(test_labels);

    return 0;
}