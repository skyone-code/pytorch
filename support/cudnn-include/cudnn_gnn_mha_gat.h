#ifndef NVK_CUDNN_GNN_MHA_GAT_H_
#define NVK_CUDNN_GNN_MHA_GAT_H_

/* Standalone cuDNN 9.28.1 GAT forward declarations for this SDK subset. */
#include "cudnn_gnn_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  CUDNN_GNN_ACT_LINEAR = 0,
  CUDNN_GNN_ACT_RELU = 1,
  CUDNN_GNN_ACT_SIGMOID = 2,
  CUDNN_GNN_ACT_TANH = 3,
  CUDNN_GNN_ACT_ELU = 4,
  CUDNN_GNN_ACT_SCALAR = 5,
  CUDNN_GNN_ACT_LEAKY_RELU = 6
} cudnnGnnActivationOp_t;

typedef struct {
  cudnnGnnActivationOp_t activation;
  float activationAlpha;
  int numHeads;
  int concatHeads;
} cudnnGnnMhaParams_t;

/* FP32 GAT forward over CSC using int32/int64 indices on the sm_86 artifact.
 * Homogeneous and bipartite source/destination features, optional edge
 * features, optional mapped edge order, optional inverted-dropout masks, all
 * seven documented activations, and concat/mean head outputs are supported.
 * Inputs, output, graph arrays, and optional masks are device buffers in the
 * current CUDA context. smScores stores logits in its first half and
 * pre-dropout normalized coefficients in its second half. GATv2, backward,
 * FP16/BF16, and NVIDIA-comparison of NaN/Inf behavior are outside this lane.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatForward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights,
    const float *dropoutMask, void *output, void *smScores, int dimNode,
    int dimEdge, const cudnnGnnMhaParams_t *params,
    cudnnDataType_t dataType);

#ifdef __cplusplus
}
#endif

#include "cudnn_gnn_mha_gat_v2.h"
#include "cudnn_gnn_mha_gat_v2_backward.h"

#endif
