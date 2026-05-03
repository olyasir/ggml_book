/*
 *  tiny_mlp.c -- the forward-pass MLP from Chapter 3, Section 3.5.
 *
 *  Builds a 4 -> 8 -> 2 multilayer perceptron by hand using ggml,
 *  fills the weights with arbitrary values, computes one forward
 *  pass, and prints the result. The point is to walk every line
 *  the chapter walks: context creation, leaf tensors, graph
 *  construction, compute, output read.
 *
 *  Requires ggml. See README.md for build instructions.
 */

#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* 1. allocate a context */
    struct ggml_init_params params = {
        /*.mem_size   =*/ 16 * 1024 * 1024,   /* 16 MB, plenty for this graph */
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "ggml_init failed\n");
        return 1;
    }

    /* 2. create the parameters and the input as leaf tensors.
     * ggml convention: ggml_new_tensor_2d(ctx, type, ne0, ne1) where ne0 is
     * the contiguous (innermost) dimension. For W in y = W x, we use
     * shape [in, out] -- the transpose of paper convention -- because
     * that lays each output row contiguous in memory, which is what the
     * matmul kernels want. */
    struct ggml_tensor * W1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8); /* [in=4, hid=8] */
    struct ggml_tensor * b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    struct ggml_tensor * W2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2); /* [hid=8, out=2] */
    struct ggml_tensor * b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    struct ggml_tensor *  x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);

    ggml_set_name(W1, "W1"); ggml_set_name(b1, "b1");
    ggml_set_name(W2, "W2"); ggml_set_name(b2, "b2");
    ggml_set_name(x,  "x");

    /* 3. fill the parameters with arbitrary values */
    for (int i = 0; i < 4 * 8; i++) ((float *) W1->data)[i] = 0.01f * (float) i;
    for (int i = 0; i < 8;     i++) ((float *) b1->data)[i] = 0.0f;
    for (int i = 0; i < 8 * 2; i++) ((float *) W2->data)[i] = 0.02f * (float) i;
    for (int i = 0; i < 2;     i++) ((float *) b2->data)[i] = 0.0f;
    for (int i = 0; i < 4;     i++) ((float *)  x->data)[i] = 1.0f;

    /* 4. build the forward graph. None of these ops compute anything;
     *    they construct nodes recording op + sources. */
    struct ggml_tensor * h = ggml_mul_mat(ctx, W1, x);    /* [8] */
    h = ggml_add(ctx, h, b1);                             /* [8] */
    h = ggml_relu(ctx, h);                                /* [8] */
    struct ggml_tensor * y = ggml_mul_mat(ctx, W2, h);    /* [2] */
    y = ggml_add(ctx, y, b2);                             /* [2] */
    ggml_set_name(y, "y");
    ggml_set_output(y);   /* tell the planner not to recycle y's buffer */

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    printf("graph nodes: %d\n", ggml_graph_n_nodes(gf));

    /* 5. compute on the CPU backend */
    ggml_graph_compute_with_ctx(ctx, gf, /*n_threads=*/ 4);

    /* 6. read the result */
    const float * yd = (const float *) y->data;
    printf("y = [%f, %f]\n", (double) yd[0], (double) yd[1]);

    ggml_free(ctx);
    return 0;
}
