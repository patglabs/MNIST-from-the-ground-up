// include base header
#include "stdio.h"

/*
INFO :structure of the network:
28x28 input layer
maxpooling layer with 2x2 window and stride of 2
convolutional layer with 16 filters of size 3x3 and stride of 1
fully connected layer with 128 neurons  
output layer with 10 neurons (for 10 classes) softmax activation function ( the other layers use relu activation function)

datastructure for each layer (we'll ignore weights for now and just focus on the dimensions of the outputs of each layer):
input layer: 28x28 array of pixel values (0-255)
maxpooling layer: 14x14 array of pixel values (0-255)
convolutional layer: 16 12x12 feature maps (after applying 3x3 filters with stride of 1)
fully connected layer: 128 neurons (each neuron has 16*12*12 = 2304 weights)
output layer: 10 neurons (each neuron has 128 weights)
*/
// start by defining each layer
// define the input layer 2d array of fp32 values (we'll normalize the pixel values to be between 0 and 1)

float input_layer[28][28];
float maxpooling_layer[14][14];
float convolutional_layer[16][12][12];
float fully_connected_layer[128];
float output_layer[10];

int main() {
   

    return 0;
}
