#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_H_

/* Standalone cuDNN 9.28.1 GATv2 forward declarations for this SDK subset. */
#include "cudnn_gnn_mha_gat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* FP32 GATv2 forward over CSC using int32/int64 indices on the sm_86
 * artifact. Homogeneous/bipartite node features, optional edge features and
 * mapped order, optional inverted-dropout masks, all documented activations,
 * and concat/mean head outputs are supported. actScores stores the activated
 * source + destination + optional edge vector for every mapped edge row, in
 * FP32, so a later backward can consume the specified saved activation.
 * smScores stores logits then pre-dropout normalized coefficients.
 * The supported compute type is FP32. NaN/Inf behavior still needs NVIDIA comparison.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatV2Forward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights,
    const float *dropoutMask, void *output, void *smScores, void *actScores,
    int dimNode, const cudnnGnnMhaParams_t *params,
    cudnnDataType_t dataType);

#ifdef __cplusplus
}
#endif

#endif
