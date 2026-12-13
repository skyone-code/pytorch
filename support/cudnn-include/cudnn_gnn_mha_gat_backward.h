#ifndef NVK_CUDNN_GNN_MHA_GAT_BACKWARD_H_
#define NVK_CUDNN_GNN_MHA_GAT_BACKWARD_H_

#include "cudnn_gnn_mha_gat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Independent cuDNN 9.28.1 GAT backward subset. Supports FP32 inputs,
 * outputs, and workspaces on sm_86. Both workspaces plus cscRevOffsets and
 * mapRevToCoo select deterministic reductions; both workspace pointers NULL
 * select atomic, nondeterministic reductions. gradSmScores stores dL/dlogit
 * in its first half and dL/d(pre-dropout softmax probability) in its second
 * half; NVIDIA's public header specifies the buffer shape but not the exact
 * split semantics, so that detail is an SDK interpretation pending comparison.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatBackward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *gradOut, const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights, const void *smScores,
    const float *dropoutMask, const float *gradAttention,
    void *gradSrcFeatures, void *gradDstFeatures, void *gradEdgeFeatures,
    void *gradWeights, void *gradSmScores, void *gradWspaceFeat,
    void *gradWspaceWeights, int dimNode, int dimEdge,
    const cudnnGnnMhaParams_t *params, cudnnDataType_t dataType,
    cudnnDataType_t gradDataType, cudnnDataType_t gradWeightType);

#ifdef __cplusplus
}
#endif

#endif
