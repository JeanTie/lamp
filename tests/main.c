#include <stdio.h>
#include <stdbool.h>
#include <assert.h>
#include <stdlib.h>
#include <math.h>

#include "../src/linear_algebra/lamp_matrix.h"
#include "../src/neural_network/lamp_nn.h"

#define LAMP_TEST_FAILED 0x00
#define LAMP_TEST_PASSED 0x01

typedef struct {
    bool (*test_function)(void);

    char *desc;
} LampTest;

bool test_matrix_fill(void) {
    LampMatrix *mat = lamp_mat_alloc(2, 2);
    LAMP_FLOAT_TYPE filler = 0.0f;
    lamp_mat_fill_with(mat, filler);

    bool filled_correctly = LAMP_TEST_PASSED;
    for (size_t i = 0; i < LAMP_MAT_NUM_ELEMENTS(mat); ++i) {
        if (mat->elements[i] != filler) {
            filled_correctly = LAMP_TEST_FAILED;
        }
    }

    lamp_mat_free(mat);
    return filled_correctly;
}

bool test_matrix_randomize(void) {
    LampMatrix *mat = lamp_mat_alloc(2, 2);
    LAMP_FLOAT_TYPE def_val = 0.0f;
    lamp_mat_fill_with(mat, def_val);

    lamp_mat_rand(mat);

    bool randomized = LAMP_TEST_FAILED;
    for (size_t i = 0; i < LAMP_MAT_NUM_ELEMENTS(mat); ++i) {
        if (mat->elements[i] != def_val) {
            randomized = LAMP_TEST_PASSED;
        }
    }

    lamp_mat_free(mat);
    return randomized;
}

bool test_matrix_equals(void) {
    const size_t rows = 2;
    const size_t cols = 2;
    LampMatrix *m1 = lamp_mat_alloc(rows, cols);
    LampMatrix *m2 = lamp_mat_alloc(rows, cols);

    lamp_mat_fill_with(m1, 0.0f);
    lamp_mat_fill_with(m2, 0.0f);

    if (!lamp_matrix_equal(m1, m2)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }

    lamp_mat_rand(m1);
    if (lamp_matrix_equal(m1, m2)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }
    lamp_mat_free(m1);

    LampMatrix *uneq_mat = lamp_mat_alloc(rows + 1, cols);
    if (lamp_matrix_equal(uneq_mat, m2)) {
        lamp_mat_free(uneq_mat);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }

    lamp_mat_free(uneq_mat);
    lamp_mat_free(m2);
    return LAMP_TEST_PASSED;
}

bool test_matrix_copies(void) {
    LampMatrix *m1 = lamp_mat_alloc(2, 2);
    lamp_mat_fill_with(m1, 0.0f);
    LampMatrix *m2 = lamp_mat_alloc_copy(m1);

    if (!lamp_matrix_equal(m1, m2)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }

    lamp_mat_fill_with(m2, 1.0f);
    lamp_mat_copy_into(m1, m2);

    if (!lamp_matrix_equal(m1, m2)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }

    lamp_mat_free(m1);
    lamp_mat_free(m2);
    return LAMP_TEST_PASSED;
}

bool test_matrix_multiplication(void) {
    // Calculate a simple example that can be verified quickly by humans
    // [3, 2, 1]
    // [1, 0, 2] M1
    //
    // [1, 2]
    // [0, 1]
    // [4, 0] M2
    //
    // [7, 8]
    // [9, 2] MR
    LampMatrix *m1 = lamp_mat_alloc(2, 3);
    LAMP_MAT_ELEMENT_AT(m1, 0, 0) = 3;
    LAMP_MAT_ELEMENT_AT(m1, 0, 1) = 2;
    LAMP_MAT_ELEMENT_AT(m1, 0, 2) = 1;
    LAMP_MAT_ELEMENT_AT(m1, 1, 0) = 1;
    LAMP_MAT_ELEMENT_AT(m1, 1, 1) = 0;
    LAMP_MAT_ELEMENT_AT(m1, 1, 2) = 2;

    LampMatrix *m2 = lamp_mat_alloc(3, 2);
    LAMP_MAT_ELEMENT_AT(m2, 0, 0) = 1;
    LAMP_MAT_ELEMENT_AT(m2, 0, 1) = 2;
    LAMP_MAT_ELEMENT_AT(m2, 1, 0) = 0;
    LAMP_MAT_ELEMENT_AT(m2, 1, 1) = 1;
    LAMP_MAT_ELEMENT_AT(m2, 2, 0) = 4;
    LAMP_MAT_ELEMENT_AT(m2, 2, 1) = 0;

    LampMatrix *mr = lamp_mat_alloc(m1->num_rows, m2->num_cols);
    LAMP_MAT_ELEMENT_AT(mr, 0, 0) = 7;
    LAMP_MAT_ELEMENT_AT(mr, 0, 1) = 8;
    LAMP_MAT_ELEMENT_AT(mr, 1, 0) = 9;
    LAMP_MAT_ELEMENT_AT(mr, 1, 1) = 2;

    LampMatrix *mt = lamp_mat_alloc_multiply(m1, m2);
    if (!lamp_matrix_equal(mt, mr)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        lamp_mat_free(mr);
        lamp_mat_free(mt);
        return LAMP_TEST_FAILED;
    }

    lamp_mat_fill_with(mt, 0.0f);
    lamp_mat_multiply_into(mt, m1, m2);

    if (!lamp_matrix_equal(mt, mr)) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        lamp_mat_free(mr);
        lamp_mat_free(mt);
        return LAMP_TEST_FAILED;
    }
    lamp_mat_free(m1);
    lamp_mat_free(m2);
    lamp_mat_free(mr);
    lamp_mat_free(mt);
    return LAMP_TEST_PASSED;
}

bool test_matrix_allocation(void) {
    LampMatrix *m = lamp_mat_alloc_identity(2);
    if (m == NULL) {
        return LAMP_TEST_FAILED;
    }

    LampMatrix *mi = lamp_mat_alloc(2, 2);
    LAMP_MAT_ELEMENT_AT(mi, 0, 0) = 1;
    LAMP_MAT_ELEMENT_AT(mi, 0, 1) = 0;
    LAMP_MAT_ELEMENT_AT(mi, 1, 0) = 0;
    LAMP_MAT_ELEMENT_AT(mi, 1, 1) = 1;

    if (!lamp_matrix_equal(m, mi)) {
        lamp_mat_free(m);
        lamp_mat_free(mi);
        return LAMP_TEST_FAILED;
    }
    lamp_mat_free(m);
    lamp_mat_free(mi);
    return LAMP_TEST_PASSED;
}

bool test_matrix_transpose(void) {
    LampMatrix *m1 = lamp_mat_alloc(3, 1);
    LAMP_MAT_ELEMENT_AT(m1, 0, 0) = 0;
    LAMP_MAT_ELEMENT_AT(m1, 1, 0) = 1;
    LAMP_MAT_ELEMENT_AT(m1, 2, 0) = 2;

    LampMatrix *m2 = lamp_mat_alloc_transpose(m1);
    if ((m1->num_rows != m2->num_cols) || (m1->num_cols != m2->num_rows) ||
        (LAMP_MAT_ELEMENT_AT(m1, 0, 0) != LAMP_MAT_ELEMENT_AT(m2, 0, 0)) ||
        (LAMP_MAT_ELEMENT_AT(m1, 1, 0) != LAMP_MAT_ELEMENT_AT(m2, 0, 1)) ||
        (LAMP_MAT_ELEMENT_AT(m1, 2, 0) != LAMP_MAT_ELEMENT_AT(m2, 0, 2))) {
        lamp_mat_free(m1);
        lamp_mat_free(m2);
        return LAMP_TEST_FAILED;
    }
    return LAMP_TEST_PASSED;
}

static LampTest matrix_tests[] = {
        {test_matrix_fill,           "Matrix fill"},
        {test_matrix_randomize,      "Matrix randomize"},
        {test_matrix_equals,         "Matrix equals"},
        {test_matrix_copies,         "Matrix copies"},
        {test_matrix_multiplication, "Matrix mult"},
        {test_matrix_allocation,     "Matrix alloc"},
        {test_matrix_transpose,      "Matrix transpose"}
};

bool test_nn_alloc(void) {
    size_t arch[] = {2, 2, 1};
    LampNN *nn = lamp_nn_alloc(arch, sizeof(arch) / sizeof(arch[0]));
    if (nn == NULL) {
        return LAMP_TEST_FAILED;
    }

    if (nn->layer_count != 3) {
        return LAMP_TEST_FAILED;
    }

    // Layer 0 (input) has no params or activation config
    if (nn->layers[0].params.weights != NULL || nn->layers[0].config != NULL) {
        return LAMP_TEST_FAILED;
    }

    if (nn->layers[0].state.activations->num_rows != arch[0] ||
        nn->layers[1].state.activations->num_rows != arch[1] ||
        nn->layers[2].state.activations->num_rows != arch[2]) {
        return LAMP_TEST_FAILED;
    }

    lamp_nn_free(nn);
    return LAMP_TEST_PASSED;
}

bool test_nn_alloc_with(void) {
    // Architectural helper should produce equivalent architecture to raw lamp_nn_alloc
    size_t arch[] = {2, 2, 1};
    LampNN *nn_raw = lamp_nn_alloc(arch, sizeof(arch) / sizeof(arch[0]));

    size_t hidden[] = {2};
    LampNN *nn_with = lamp_nn_alloc_with(2, 1, hidden, 1);

    bool ok = LAMP_TEST_PASSED;

    if (nn_raw->layer_count != nn_with->layer_count) {
        ok = LAMP_TEST_FAILED;
    }

    if (ok == LAMP_TEST_PASSED) {
        for (size_t i = 0; i < nn_raw->layer_count && ok == LAMP_TEST_PASSED; ++i) {
            if (nn_raw->layers[i].state.activations->num_rows != nn_with->layers[i].state.activations->num_rows) {
                ok = LAMP_TEST_FAILED;
            }
        }
    }

    lamp_nn_free(nn_raw);
    lamp_nn_free(nn_with);
    return ok;
}

bool test_nn_forward_single(void) {
    srand(42);
    size_t hidden[] = {2};
    LampNN *nn_raw = lamp_nn_alloc_with(2, 1, hidden, 1);

    // Make a second identical copy network for comparison
    srand(42);
    size_t hidden2[] = {2};
    LampNN *nn_test = lamp_nn_alloc_with(2, 1, hidden2, 1);

    const float sample_data[] = {1.0f, 0.8f};
    const LampMatrix *sample = lamp_mat_alloc_from_array(2, 1, sample_data);

    LAMP_MAT_ELEMENT_AT(nn_raw->layers[0].state.activations, 0, 0) = LAMP_MAT_ELEMENT_AT(sample, 0, 0);
    LAMP_MAT_ELEMENT_AT(nn_raw->layers[0].state.activations, 1, 0) = LAMP_MAT_ELEMENT_AT(sample, 1, 0);
    lamp_nn_forward(nn_raw);

    lamp_nn_forward_single(nn_test, sample);

    const float out_a = LAMP_MAT_ELEMENT_AT(nn_raw->layers[nn_raw->layer_count - 1].state.activations, 0, 0);
    const float out_b = LAMP_MAT_ELEMENT_AT(nn_test->layers[nn_test->layer_count - 1].state.activations, 0, 0);

    bool ok = LAMP_TEST_PASSED;

    if (out_a != out_b) {
        ok = LAMP_TEST_FAILED;
    }

    return ok;
}

bool test_nn_get_output(void) {
    srand(42);
    size_t hidden[] = {2};
    LampNN *nn = lamp_nn_alloc_with(2, 1, hidden, 1);

    float sample_data[] = {1.0f, 0.5f};
    LampMatrix *sample = lamp_mat_alloc_from_array(2, 1, sample_data);
    lamp_nn_forward_single(nn, sample);

    const LampMatrix *output = lamp_nn_get_output(nn);

    bool ok = LAMP_TEST_PASSED;
    if (output == NULL || output->num_rows != 1 || output->num_cols != 1) {
        ok = LAMP_TEST_FAILED;
    }

    // Verify it matches direct access to last layer activations
    const LampMatrix *direct_output = nn->layers[nn->layer_count - 1].state.activations;
    if (output != direct_output) {
        ok = LAMP_TEST_FAILED;
    }

    lamp_nn_free(nn);
    return ok;
}

// Real gradient check: compares the analytic gradients produced by
// lamp_nn_backprop against central-difference numerical gradients of the loss.
//
// Convention note: lamp_nn_loss returns the mean of per-sample sum((a - t)^2),
// while backprop's output delta is (a - t) * f'(z) - the gradient of HALF that
// loss. So grad_w / grad_b must equal the numerical gradient of loss / 2.
//
// Important: an actual weight update (learning_rate > 0) runs BEFORE the check.
// A single gradient call on a freshly allocated network cannot catch cached
// values (e.g. weight_trans) that only go stale once weights have changed.
bool test_nn_backprop_gradient_check(void) {
    srand(42);
    size_t arch[] = {2, 3, 1};
    LampNN *nn = lamp_nn_alloc(arch, sizeof(arch) / sizeof(arch[0]));
    lamp_nn_set_activation(nn, &LAMP_ACTIVATION_SIGMOID);

    float input_data[] = {0.5f, 0.3f};
    float target_data[] = {0.9f};
    LampMatrix *input = lamp_mat_alloc_from_array(1, 2, input_data);
    LampMatrix *target = lamp_mat_alloc_from_array(1, 1, target_data);

    // Phase 1: two real training steps so weights move away from their
    // initial (alloc-time) values.
    LAMP_FLOAT_TYPE unused_loss = 0.0f;
    lamp_nn_backprop(nn, input, target, 1.0f, &unused_loss);
    lamp_nn_backprop(nn, input, target, 1.0f, &unused_loss);

    // Phase 2: gradient-only pass (learning_rate == 0 leaves weights untouched)
    // and fill grad_w / grad_b with the analytic gradients.
    lamp_nn_backprop(nn, input, target, 0.0f, &unused_loss);

    const LAMP_FLOAT_TYPE eps = 1e-3f;
    const LAMP_FLOAT_TYPE rel_tol = 1e-2f;
    bool ok = LAMP_TEST_PASSED;

    for (size_t i = 1; i < nn->layer_count; ++i) {
        LampNNLayerParams *params = &nn->layers[i].params;

        for (size_t r = 0; r < params->weights->num_rows; ++r) {
            for (size_t c = 0; c < params->weights->num_cols; ++c) {
                size_t idx = r * params->weights->num_cols + c;
                LAMP_FLOAT_TYPE w_orig = params->weights->elements[idx];

                params->weights->elements[idx] = w_orig + eps;
                LAMP_FLOAT_TYPE loss_plus = lamp_nn_loss(nn, input, target);
                params->weights->elements[idx] = w_orig - eps;
                LAMP_FLOAT_TYPE loss_minus = lamp_nn_loss(nn, input, target);
                params->weights->elements[idx] = w_orig;

                LAMP_FLOAT_TYPE numerical = (loss_plus - loss_minus) / (2.0f * eps) * 0.5f;
                LAMP_FLOAT_TYPE analytic = params->grad_w->elements[idx];
                LAMP_FLOAT_TYPE rel_err =
                        fabs(analytic - numerical) / (fabs(analytic) + fabs(numerical) + 1e-6f);
                if (rel_err > rel_tol) {
                    printf("GRADIENT MISMATCH: layer %zu weight [%zu][%zu] "
                           "analytic=%.6f numerical=%.6f rel_err=%.4f\n",
                           i, r, c, analytic, numerical, rel_err);
                    ok = LAMP_TEST_FAILED;
                }
            }
        }

        for (size_t r = 0; r < params->bias->num_rows; ++r) {
            LAMP_FLOAT_TYPE b_orig = params->bias->elements[r];

            params->bias->elements[r] = b_orig + eps;
            LAMP_FLOAT_TYPE loss_plus = lamp_nn_loss(nn, input, target);
            params->bias->elements[r] = b_orig - eps;
            LAMP_FLOAT_TYPE loss_minus = lamp_nn_loss(nn, input, target);
            params->bias->elements[r] = b_orig;

            LAMP_FLOAT_TYPE numerical = (loss_plus - loss_minus) / (2.0f * eps) * 0.5f;
            LAMP_FLOAT_TYPE analytic = params->grad_b->elements[r];
            LAMP_FLOAT_TYPE rel_err =
                    fabs(analytic - numerical) / (fabs(analytic) + fabs(numerical) + 1e-6f);
            if (rel_err > rel_tol) {
                printf("GRADIENT MISMATCH: layer %zu bias [%zu] "
                       "analytic=%.6f numerical=%.6f rel_err=%.4f\n",
                       i, r, analytic, numerical, rel_err);
                ok = LAMP_TEST_FAILED;
            }
        }
    }

    lamp_mat_free(input);
    lamp_mat_free(target);
    lamp_nn_free(nn);
    return ok;
}

static LampTest nn_tests[] = {
    {test_nn_alloc, "NN alloc"},
    {test_nn_alloc_with, "NN alloc_with"},
    {test_nn_forward_single, "NN forward single"},
    {test_nn_get_output, "NN get output"},
    {test_nn_backprop_gradient_check, "NN backprop gradient check"}
};

static void show_result(bool success, char *test_name) {
    printf("TEST: %s \t%s\n", test_name, success == LAMP_TEST_PASSED ? "SUCCESS" : "FAILED");
}

static bool run_test(const LampTest *test) {
    assert(test != NULL);
    return test->test_function();
}

int main() {
    printf("LAMP Tests Matrix\n");

    int number_of_matrix_test = sizeof(matrix_tests) / sizeof(matrix_tests[0]);
    for (int i = 0; i < number_of_matrix_test; ++i) {
        show_result(run_test(&matrix_tests[i]), matrix_tests[i].desc);
    }

    printf("\nLAMP Tests NN\n");
    int number_of_nn_tests = sizeof(nn_tests) / sizeof(nn_tests[0]);
    for (int i = 0; i < number_of_nn_tests; ++i) {
        show_result(run_test(&nn_tests[i]), nn_tests[i].desc);
    }


    return 0;
}
