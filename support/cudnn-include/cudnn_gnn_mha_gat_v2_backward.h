#ifndef NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_H_
#define NVK_CUDNN_GNN_MHA_GAT_V2_BACKWARD_H_

#include "cudnn_gnn_mha_gat_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Independent cuDNN 9.28.1 GATv2 backward subset. Supports FP32 inputs,
 * outputs, and workspaces on sm_86. The forward actScores buffer contains
 * activated edge vectors in mapped COO order. Both workspaces plus reverse
 * graph metadata select deterministic reduction; both NULL select atomic
 * accumulation. gradWeights may be NULL. NVIDIA documents gradSmScores size
 * and ordering but not its two-half element semantics; this implementation
 * records dL/dlogit in its first half and dL/d(pre-dropout probability) in its
 * second half as an SDK interpretation pending NVIDIA comparison.
 *
 * The first call must occur outside stream capture to load and cache the
 * cubin. Once initialized for a context, launches are queued on the caller's
 * stream and can be captured without a host synchronization.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatV2Backward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *gradOut, const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights, const void *smScores,
    const void *actScores, const float *dropoutMask,
    const float *gradAttention, void *gradSrcFeatures, void *gradDstFeatures,
    void *gradEdgeFeatures, void *gradWeights, void *gradSmScores,
    void *gradWspaceFeat, void *gradWspaceWeights, int dimNode,
    const cudnnGnnMhaParams_t *params, cudnnDataType_t dataType,
    cudnnDataType_t gradType);

#ifdef __cplusplus
}
#endif

#endif
