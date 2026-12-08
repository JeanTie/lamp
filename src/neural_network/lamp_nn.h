//
// Created by Jan Thieme on 22.02.2025.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NON INFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
//

#ifndef LAMP_LAMP_NN_H
#define LAMP_LAMP_NN_H

#include "../linear_algebra/lamp_matrix.h"

typedef struct {
    LAMP_FLOAT_TYPE (*activate)(LAMP_FLOAT_TYPE x);
    LAMP_FLOAT_TYPE (*derivative)(LAMP_FLOAT_TYPE x);
    const char *name;
    float learning_rate;
} LampNNActivationConfig;

// A layer contains artificial neurons - most of the time depicted as circles.
// These neurons are "activated". For our purpose activation describes a value
// between 0 (not activated) and 1 (fully activated).
typedef struct {
    LampMatrix *activations;
    LampMatrix *pre_activations;  // Z = W*A_prev + B (cached from forward pass)
} LampNNLayerState;

// Weights shape: [rows = this layer's neurons, cols = previous layer's neurons].
// All pointers are NULL for layer 0 (the input layer), which has no params.
typedef struct {
    LampMatrix *weights;
    LampMatrix *bias;         // [rows, 1]
    LampMatrix *grad_w;
    LampMatrix *grad_b;
    LampMatrix *weight_trans; // transpose of weights, refreshed at the start of each backprop
} LampNNLayerParams;

// Layer 0 is the input layer: activations only, params and config are NULL.
// Each layer i >= 1 owns the weights and bias of the connection from layer i-1.
typedef struct {
    LampNNLayerState state;
    LampNNLayerParams params;
    const LampNNActivationConfig *config; // NULL for the input layer
} LampNNLayer;

typedef enum {
    LAMP_TRAIN_BACKPROP,
    LAMP_TRAIN_FINITE_DIFF
} LampNNTrainingAlgorithm;

typedef struct {
    LAMP_FLOAT_TYPE learning_rate;
    LAMP_FLOAT_TYPE lr_decay;          // multiplier applied per epoch (1.0 = none)
    LampNNTrainingAlgorithm algorithm;
    LAMP_FLOAT_TYPE finite_diff_step;  // used if algorithm == FINITE_DIFF
    size_t max_epochs;                 // 0 = unlimited
    LAMP_FLOAT_TYPE target_loss;       // 0.0 = run to max_epochs
} LampNNTrainingConfig;

// Bump allocator - embedded in LampNN, owned and freed by it.
typedef struct {
    void *ptr;
    size_t capacity;
    size_t offset;
} LampArena;

typedef struct {
    LampNNLayer *layers;
    size_t layer_count;

    LampArena arena;
} LampNN;

/* Predefined activation function configs - use with lamp_nn_set_activation */
extern LampNNActivationConfig LAMP_ACTIVATION_SIGMOID;
extern LampNNActivationConfig LAMP_ACTIVATION_RELU;
extern LampNNActivationConfig LAMP_ACTIVATION_TANH;

// Allocate neural network with specified architecture.
// The architecture is specified by an array of values, that describe the number of neurons
// of their corresponding layer.
// E.g [2, 2, 1] => 2 input neuron, 2 hidden neuron, 1 output neuron => 3 layers
LampNN *lamp_nn_alloc(const size_t architecture[], size_t layer_count);

// Split input/output from hidden layers for clarity:
// input_nodes neurons + hidden_layers of (hidden_activations) + output_nodes neurons.
// Equivalent to lamp_nn_alloc with [input, h1, ..., hn, output] and count == n + 2.
LampNN *lamp_nn_alloc_with(size_t input_nodes, size_t hidden_layers, const size_t hidden_activations[], size_t output_nodes);

// Set the activation config for every trainable layer (layers 1..layer_count-1).
void lamp_nn_set_activation(LampNN *nn, const LampNNActivationConfig *config);

// Set the activation config for a single trainable layer (layer_index >= 1).
void lamp_nn_layer_set_activation(LampNN *nn, size_t layer_index, const LampNNActivationConfig *config);

void lamp_nn_free(LampNN *nn);

void lamp_nn_forward(LampNN *nn);

void lamp_nn_forward_single(LampNN *nn, const LampMatrix *sample);

const LampMatrix *lamp_nn_get_output(const LampNN *nn);

LAMP_FLOAT_TYPE lamp_nn_loss(LampNN *nn, const LampMatrix *input, const LampMatrix *target);

void lamp_nn_apply_finite_diff_gradients(LampNN *nn, const LampMatrix *input, const LampMatrix *target,
                                         LAMP_FLOAT_TYPE finite_diff_step, LAMP_FLOAT_TYPE learning_rate);

void lamp_nn_backprop(LampNN *nn, const LampMatrix *input, const LampMatrix* target,
                      LAMP_FLOAT_TYPE learning_rate, LAMP_FLOAT_TYPE *out_loss);

void lamp_nn_training_config_init(LampNNTrainingConfig *config);

LampNNTrainingConfig lamp_nn_configure_training(LAMP_FLOAT_TYPE learning_rate,
                                                LAMP_FLOAT_TYPE lr_decay,
                                                LampNNTrainingAlgorithm algorithm);

LAMP_FLOAT_TYPE lamp_nn_train(LampNN *nn, const LampNNTrainingConfig *config,
                              const LampMatrix *input, const LampMatrix *target);

LAMP_FLOAT_TYPE lamp_nn_train_sample(LampNN *nn, const LampMatrix *sample_row,
                                      const LampMatrix *target_row, LAMP_FLOAT_TYPE learning_rate_override);

void lamp_nn_print(const LampNN *nn);

// Print architecture information.
void lamp_nn_print_architecture(const LampNN *nn);

#endif //LAMP_LAMP_NN_H
