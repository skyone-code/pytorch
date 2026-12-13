/*
 * Copyright 2014-2026 NVIDIA Corporation.  All rights reserved.
 *
 * NOTICE TO LICENSEE:
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 *
 * These Licensed Deliverables contained herein is PROPRIETARY and
 * CONFIDENTIAL to NVIDIA and is being provided under the terms and
 * conditions of a form of NVIDIA software license agreement by and
 * between NVIDIA and Licensee ("License Agreement") or electronically
 * accepted by Licensee.  Notwithstanding any terms or conditions to
 * the contrary in the License Agreement, reproduction or disclosure
 * of the Licensed Deliverables to any third party without the express
 * written consent of NVIDIA is prohibited.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 *
 * Any use of the Licensed Deliverables in individual and commercial
 * software must include, in the user documentation and internal
 * comments to the code, the above Disclaimer and U.S. Government End
 * Users Notice.
 */

/*
 *  cudnn_gnn_ops : cuDNN's GNN (Graph Neural Network) operations.
 *
 *  Provides direct function-call APIs for GNN kernels (CSC graph aggregation,
 *  etc.) using NVRTC runtime compilation.
 */

#if !defined(CUDNN_GNN_OPS_H_)
#define CUDNN_GNN_OPS_H_

#pragma once

#include <cuda_runtime_api.h>

#include "cudnn_version.h"
#include "cudnn_ops.h"

#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* Aggregation operation for GNN CSC graph aggregation */
typedef enum {
    CUDNN_GNN_AGG_SUM  = 0,
    CUDNN_GNN_AGG_MEAN = 1,
    CUDNN_GNN_AGG_MAX  = 2,
    CUDNN_GNN_AGG_MIN  = 3,
} cudnnGnnAggOp_t;

/*
 * cudnnGnnCscGraph_t
 *
 * CSC-format graph descriptor. All pointer fields refer to device memory whose
 * element type matches idxType (CUDNN_DATA_INT32 or CUDNN_DATA_INT64).
 *
 * mapCscToCoo and mapRevToCoo are optional remapping arrays of length nIndices.
 * They are only needed when edge features are stored in a different order from
 * the CSC/reversed-CSC index arrays:
 *   mapCscToCoo[i] = position in the edge-feature table corresponding to
 *                    cscIndices[i].  NULL if edge features are already in
 *                    CSC index order.
 *   mapRevToCoo[i] = same mapping for the reversed graph (used by backward).
 *                    NULL if not needed.
 */
typedef struct {
    const void *cscOffsets;    /* length nDstNodes + 1 */
    const void *cscIndices;    /* length nIndices */
    const void *mapCscToCoo;   /* optional; length nIndices; NULL if edge features are in CSC order */
    const void *mapRevToCoo;   /* optional; length nIndices; NULL if not needed */
    int64_t nSrcNodes;
    int64_t nDstNodes;
    int64_t nIndices;
    cudnnDataType_t idxType;   /* CUDNN_DATA_INT32 or CUDNN_DATA_INT64 */
    /* Reversed-CSC arrays — required for deterministic backward (gradWspaceFeat != NULL).
     * Zero-init (NULL) for forward-only and non-deterministic backward callers. */
    const void *cscRevOffsets; /* optional; length nSrcNodes + 1; NULL if non-det bwd */
} cudnnGnnCscGraph_t;

/*
 * cudnnGnnAggHgBasisPostForward
 *
 * Aggregates source-node features by edge type, then combines the per-type sums
 * into basis outputs. With normByEdgeType, each sum is divided by the number of
 * incoming edges of that type. Requires SM 8.0 (Ampere) or later.
 *
 * Parameters:
 *   stream          - CUDA stream for kernel launch (NULL for default stream).
 *   graph           - CSC graph descriptor; see cudnnGnnCscGraph_t.
 *   edgeTypes       - edge types in CSC order, device memory, [nIndices] INT32;
 *                     each value must be in [0, nEdgeTypes).
 *   nEdgeTypes      - number of edge types; must be positive.
 *   srcFeatures     - source-node features, device memory, [nSrcNodes, dim] FP32.
 *   weightsComb     - basis weights, device memory, [nEdgeTypes, nBases] FP32;
 *                     NULL selects one output basis per edge type.
 *   output          - output features, device memory,
 *                     [nDstNodes, dim * (effectiveBases + concatOwn)] FP32,
 *                     where effectiveBases is nBases with weightsComb, or
 *                     nEdgeTypes without it. Each row contains the basis outputs
 *                     followed by srcFeatures[dst] when concatOwn is 1.
 *   dim             - feature dimension per source node; must be positive.
 *   nBases          - number of bases when weightsComb is non-NULL; otherwise ignored.
 *   concatOwn       - 0 or 1; append srcFeatures[dst] when 1. Requires
 *                     nDstNodes <= nSrcNodes.
 *   normByEdgeType  - 0 or 1; normalize each per-type sum when 1.
 *
 * The output row width dim * (effectiveBases + concatOwn) must not exceed
 * 2147483392 (INT_MAX - 255); larger widths return CUDNN_STATUS_BAD_PARAM.
 *
 * Returns:
 *   CUDNN_STATUS_SUCCESS                                  on success
 *   CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH              below SM 8.0
 *   CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT if shared memory is insufficient
 *   CUDNN_STATUS_BAD_PARAM                                for invalid arguments
 *   CUDNN_STATUS_INTERNAL_ERROR                           if a device query fails
 *   CUDNN_STATUS_EXECUTION_FAILED                         if compilation or launch fails
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnAggHgBasisPostForward(cudaStream_t stream,
                              const cudnnGnnCscGraph_t *graph,
                              const int32_t *edgeTypes,
                              int nEdgeTypes,
                              const float *srcFeatures,
                              const float *weightsComb,
                              float *output,
                              int dim,
                              int nBases,
                              int concatOwn,
                              int normByEdgeType);

/*
 * cudnnGnnAggHgBasisPostBackward
 *
 * Computes gradients for cudnnGnnAggHgBasisPostForward. Input and weight
 * gradients use atomic-add, so their accumulation order may vary across runs.
 * Requested gradient outputs are zeroed and overwritten. Requires SM 8.0
 * (Ampere) or later.
 *
 * Parameters:
 *   stream          - CUDA stream for kernel launch (NULL for default stream).
 *   graph           - CSC graph descriptor; must match the forward call.
 *   edgeTypes       - edge types in CSC order, device memory, [nIndices] INT32;
 *                     must match the forward call.
 *   nEdgeTypes      - number of edge types; must match the forward call.
 *   gradOutput      - upstream gradient, device memory,
 *                     [nDstNodes, dim * (effectiveBases + concatOwn)] FP32;
 *                     layout must match the forward output.
 *   srcFeatures     - source-node features, device memory, [nSrcNodes, dim] FP32;
 *                     must match the forward call.
 *   weightsComb     - basis weights, device memory, [nEdgeTypes, nBases] FP32;
 *                     may be NULL, as in the forward call.
 *   gradSrcFeatures - output: source-node feature gradient, device memory, [nSrcNodes, dim] FP32;
 *                     may be NULL if only gradWeights is requested.
 *   gradWeights     - output: weight gradient, device memory,
 *                     [nEdgeTypes, nBases] FP32; may be NULL. Requires weightsComb.
 *   dim             - feature dimension per source node; must match the forward call.
 *   nBases          - number of bases; must match the forward call when weightsComb
 *                     is non-NULL, otherwise ignored.
 *   concatOwn       - 0 or 1; must match the forward call.
 *   normByEdgeType  - 0 or 1; must match the forward call.
 *
 * At least one of gradSrcFeatures and gradWeights must be non-NULL. effectiveBases is
 * nBases with weightsComb, or nEdgeTypes without it.
 * The output row width limit documented for the forward call also applies here.
 *
 * Returns:
 *   CUDNN_STATUS_SUCCESS                                  on success
 *   CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH              below SM 8.0
 *   CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT if shared memory is insufficient
 *   CUDNN_STATUS_BAD_PARAM                                for invalid arguments
 *   CUDNN_STATUS_INTERNAL_ERROR                           if a device query fails
 *   CUDNN_STATUS_EXECUTION_FAILED                         if compilation, zeroing, or launch fails
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnAggHgBasisPostBackward(cudaStream_t stream,
                               const cudnnGnnCscGraph_t *graph,
                               const int32_t *edgeTypes,
                               int nEdgeTypes,
                               const float *gradOutput,
                               const float *srcFeatures,
                               const float *weightsComb,
                               float *gradSrcFeatures,
                               float *gradWeights,
                               int dim,
                               int nBases,
                               int concatOwn,
                               int normByEdgeType);

/*
 * cudnnGnnAggSimpleForward
 *
 * Performs neighborhood aggregation on a CSC-format graph using NVRTC-compiled
 * kernels (JIT-compiled on first call per (dataType, idxType), cached thereafter).
 * The JIT cache is process-global and thread-safe.
 *
 * For each destination node, aggregates features from its source neighbors
 * using the specified operation (sum, mean, max, min).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * Parameters:
 *   stream          - CUDA stream for kernel launch (NULL for default stream)
 *   graph           - CSC graph descriptor; see cudnnGnnCscGraph_t
 *   nodeFeatures    - input node features, device memory, [nSrcNodes * nodeFeatDim].
 *                     NULL iff nodeFeatDim == 0 (pure edge aggregation).
 *   edgeFeatures    - input edge features, device memory, [nIndices * edgeFeatDim].
 *                     NULL iff edgeFeatDim == 0.
 *   concatFeatures  - per-destination-node features to pass through without aggregation,
 *                     device memory, [nDstNodes * concatFeatDim]. These are appended
 *                     as-is to each output row and are not aggregated over neighbors.
 *                     NULL iff concatFeatDim == 0.
 *   output          - output features, device memory,
 *                     [nDstNodes * (nodeFeatDim + edgeFeatDim + concatFeatDim)].
 *                     Layout per row: [aggregated_node | aggregated_edge | concat].
 *   outPositions    - argmax/argmin source-neighbor indices (MAX/MIN only), device memory,
 *                     [nDstNodes * (nodeFeatDim + edgeFeatDim)], integer type matching
 *                     graph.idxType. Must be non-NULL for MAX/MIN; pass NULL for SUM/MEAN.
 *                     Required by cudnnGnnAggSimpleBackward for MAX/MIN.
 *   nodeFeatDim     - feature dimension per node; 0 for pure edge aggregation.
 *                     At least one of nodeFeatDim and edgeFeatDim must be > 0.
 *   edgeFeatDim     - feature dimension per edge; 0 iff edgeFeatures is NULL.
 *   concatFeatDim   - pass-through feature dimension per destination node;
 *                     0 iff concatFeatures is NULL.
 *   dataType        - element type for all feature arrays. Supported: FLOAT, HALF, BFLOAT16.
 *   aggOp           - aggregation operation: SUM, MEAN, MAX, or MIN.
 *
 * Returns:
 *   CUDNN_STATUS_SUCCESS                      on success
 *   CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH  if the current device is below SM 8.0
 *   CUDNN_STATUS_BAD_PARAM                    if any pointer/dimension constraint is violated
 *   CUDNN_STATUS_INTERNAL_ERROR               if the CUDA device query fails unexpectedly
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnAggSimpleForward(cudaStream_t stream,
                         const cudnnGnnCscGraph_t *graph,
                         const void *nodeFeatures,
                         const void *edgeFeatures,
                         const void *concatFeatures,
                         void *output,
                         void *outPositions,
                         int nodeFeatDim,
                         int edgeFeatDim,
                         int concatFeatDim,
                         cudnnDataType_t dataType,
                         cudnnGnnAggOp_t aggOp);

/*
 * cudnnGnnAggSimpleBackward
 *
 * Computes gradients for cudnnGnnAggSimpleForward. For each destination node, reads
 * the upstream gradient and scatters contributions back to source neighbors via
 * atomic-add (non-deterministic across runs; order of atomics is not guaranteed).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * Parameters:
 *   stream              - CUDA stream for kernel launch (NULL for default stream)
 *   graph               - CSC graph descriptor; must be identical to the forward call.
 *   gradOutput          - upstream gradient, device memory,
 *                         [nDstNodes * (nodeFeatDim + edgeFeatDim + concatFeatDim)].
 *                         Layout must match the forward output buffer.
 *   outPositions        - argmax/argmin indices written by the forward pass, device memory,
 *                         [nDstNodes * (nodeFeatDim + edgeFeatDim)], integer type matching
 *                         graph.idxType. Required for MAX/MIN; pass NULL for SUM/MEAN.
 *   gradNodeFeatures    - output: grad w.r.t. node features, device memory,
 *                         [nSrcNodes * nodeFeatDim]. NULL iff nodeFeatDim == 0.
 *                         Must be zero-initialised by the caller (kernel uses atomic-add).
 *   gradEdgeFeatures    - output: grad w.r.t. edge features, device memory,
 *                         [nIndices * edgeFeatDim]. NULL iff edgeFeatDim == 0.
 *                         Must be zero-initialised by the caller (kernel uses atomic-add).
 *   gradConcatFeatures  - output: grad w.r.t. pass-through concat features, device memory,
 *                         [nDstNodes * concatFeatDim]. NULL iff concatFeatDim == 0.
 *                         Written directly (one row per dst node, no atomics).
 *   nodeFeatDim         - feature dimension per node; must match the forward call.
 *   edgeFeatDim         - feature dimension per edge; must match the forward call.
 *   concatFeatDim       - pass-through feature dimension; must match the forward call.
 *   dataType            - element type; must match the forward call.
 *   aggOp               - aggregation operation; must match the forward call.
 *
 * Returns:
 *   CUDNN_STATUS_SUCCESS                      on success
 *   CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH  if the current device is below SM 8.0
 *   CUDNN_STATUS_BAD_PARAM                    if any pointer/dimension constraint is violated
 *   CUDNN_STATUS_INTERNAL_ERROR               if the CUDA device query fails unexpectedly
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnAggSimpleBackward(cudaStream_t stream,
                          const cudnnGnnCscGraph_t *graph,
                          const void *gradOutput,
                          const void *outPositions,
                          void *gradNodeFeatures,
                          void *gradEdgeFeatures,
                          void *gradConcatFeatures,
                          int nodeFeatDim,
                          int edgeFeatDim,
                          int concatFeatDim,
                          cudnnDataType_t dataType,
                          cudnnGnnAggOp_t aggOp);

/* Activation applied to attention logits in GAT (mirrors cugraph ActivationOpT) */
typedef enum {
    CUDNN_GNN_ACT_LINEAR      = 0,
    CUDNN_GNN_ACT_RELU        = 1,
    CUDNN_GNN_ACT_SIGMOID     = 2,
    CUDNN_GNN_ACT_TANH        = 3,
    CUDNN_GNN_ACT_ELU         = 4,
    CUDNN_GNN_ACT_SCALAR      = 5,
    CUDNN_GNN_ACT_LEAKY_RELU  = 6,
} cudnnGnnActivationOp_t;

/*
 * cudnnGnnMhaParams_t
 *
 * GAT multi-head attention parameters (mirrors cugraph::ops::mha_params +
 * activation_params).
 */
typedef struct {
    cudnnGnnActivationOp_t activation;      /* activation applied to attention logits */
    float                  activationAlpha; /* leaky-relu negative slope (> 0) / scalar alpha;
                                               ELU uses a fixed alpha of 1 */
    int                    numHeads;
    int                    concatHeads;     /* bool: concat (1) vs average (0) heads */
} cudnnGnnMhaParams_t;

/*
 * cudnnGnnMhaGatForward
 *
 * GAT-style multi-head attention forward, node-to-node (n2n), on a CSC-format
 * graph using NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * For each destination node, computes attention coefficients over its source
 * neighbors from the node (and optional edge) features and per-head attention
 * weights, applies the activation + softmax, and aggregates the neighbor
 * features into the output.
 *
 * Parameters:
 *   stream        - CUDA stream for kernel launch
 *   graph         - CSC graph descriptor; see cudnnGnnCscGraph_t
 *   srcFeatures   - input source features, device memory, [nSrcNodes * dimNode]
 *   dstFeatures   - input destination features, device memory, [nDstNodes * dimNode]
 *   edgeFeatures  - input edge features, device memory, [nIndices * dimEdge].
 *                   NULL if unused (then dimEdge must be 0).
 *   attnWeights   - per-head attention weights, device memory,
 *                   [2*dimNode + dimEdge] (src | dst | edge weights)
 *   dropoutMask   - optional inverted-dropout factors, device memory,
 *                   [numHeads * nIndices] (float), head-major. May be NULL.
 *                   When graph->mapCscToCoo is non-NULL, entries use the same
 *                   edge ordering as edgeFeatures.
 *   output        - output features, device memory,
 *                   [nDstNodes * (concatHeads ? dimNode : dimHead)]
 *   smScores      - pre-softmax logits followed by normalized attention coefficients,
 *                   device memory, [2 * numHeads * nIndices]. ALWAYS float,
 *                   regardless of dataType. The second half can be exposed as the
 *                   attention result; multiply it by dropoutMask when non-NULL
 *                   to obtain the post-dropout coefficients used for aggregation.
 *                   When graph->mapCscToCoo is non-NULL, entries use the same
 *                   edge ordering as edgeFeatures.
 *   dimNode       - node feature dimension; must be a multiple of numHeads
 *   dimEdge       - edge feature dimension; 0 iff edgeFeatures is NULL, else a
 *                   multiple of numHeads
 *   params        - multi-head attention parameters; see cudnnGnnMhaParams_t.
 *   dataType      - element type of features/weights/output. Supported: FLOAT,
 *                   HALF, BFLOAT16.
 *
 * Note: dimHead = dimNode / numHeads is computed internally.
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaGatForward(cudaStream_t stream,
                      const cudnnGnnCscGraph_t *graph,
                      const void *srcFeatures,
                      const void *dstFeatures,
                      const void *edgeFeatures,
                      const void *attnWeights,
                      const float *dropoutMask,
                      void *output,
                      void *smScores,
                      int dimNode,
                      int dimEdge,
                      const cudnnGnnMhaParams_t *params,
                      cudnnDataType_t dataType);

/*
 * cudnnGnnMhaGatBackward
 *
 * GAT-style multi-head attention backward, node-to-node (n2n), on a CSC-format
 * graph using NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, gradDataType, gradWeightType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * Parameters:
 *   stream            - CUDA stream for kernel launch
 *   graph             - CSC graph descriptor; see cudnnGnnCscGraph_t.
 *                       For deterministic backward, graph.cscRevOffsets must be non-NULL.
 *   gradOut           - upstream gradient, device memory,
 *                       [nDstNodes * (concatHeads ? dimNode : dimHead)] (DataT);
 *                       must match the shape of the forward output buffer
 *   srcFeatures       - saved forward source features, [nSrcNodes * dimNode] (DataT)
 *   dstFeatures       - saved forward destination features, [nDstNodes * dimNode] (DataT)
 *   edgeFeatures      - saved forward input edge features, [nIndices * dimEdge] (DataT).
 *                       NULL if dimEdge is 0.
 *   attnWeights       - saved forward attention weights, [2*dimNode + dimEdge] (DataT)
 *   smScores          - saved forward softmax scores, [2 * numHeads * nIndices] (float).
 *                       When graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures.
 *   dropoutMask       - optional inverted-dropout factors used by forward, device memory,
 *                       [numHeads * nIndices] (float), head-major. May be NULL.
 *                       When graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures.
 *   gradAttention     - optional gradient for returned post-dropout attention coefficients,
 *                       device memory, [numHeads * nIndices] (float), head-major. May be NULL.
 *                       When graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures and smScores.
 *   gradSrcFeatures   - output source-feature gradient, [nSrcNodes * dimNode] (GradDataT).
 *   gradDstFeatures   - output destination-feature gradient, [nDstNodes * dimNode] (GradDataT).
 *                       Both are initialized internally; alias them for homogeneous input.
 *   gradEdgeFeatures  - output grad w.r.t. edge features, [nIndices * dimEdge] (GradDataT).
 *                       NULL if dimEdge is 0.
 *                       Written directly by the kernel; no caller initialization required.
 *   gradWeights       - output grad w.r.t. attention weights, [2*dimNode + dimEdge] (GradWeightT).
 *                       Initialized internally before non-deterministic accumulation.
 *   gradSmScores      - output grad w.r.t. softmax scores, [2*numHeads*nIndices] (float).
 *                       Always written by the kernel; must be non-NULL.
 *                       When graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures and smScores.
 *   gradWspaceFeat    - workspace for deterministic node-feature grad reduction,
 *                       [nIndices * dimNode] (GradDataT). NULL for non-det bwd.
 *                       Initialized internally before deterministic accumulation.
 *   gradWspaceWeights - workspace for deterministic weight grad reduction,
 *                       [nDstNodes * (2*dimNode + dimEdge)] (GradWeightT). NULL for non-det bwd.
 *                       Zeroed internally per destination node; no caller init required.
 *   dimNode           - node feature dimension; must equal the forward dimNode
 *   dimEdge           - edge feature dimension; 0 iff edgeFeatures is NULL
 *   params            - multi-head attention parameters; must match the forward call.
 *   dataType          - element type of forward features/weights (DataT). Supported: FLOAT, HALF, BF16.
 *   gradDataType      - element type for gradSrcFeatures, gradDstFeatures, and gradEdgeFeatures outputs.
 *                       Supported: FLOAT, HALF, BF16 (must match dataType or be FLOAT).
 *   gradWeightType    - element type for grad_weights output.
 *                       Supported: FLOAT, HALF, BF16 (must match dataType or be FLOAT).
 *
 * Deterministic vs non-deterministic backward:
 *   Pass both gradWspaceFeat and gradWspaceWeights non-NULL (and graph.cscRevOffsets
 *   and graph.mapRevToCoo non-NULL) to enable deterministic backward using
 *   workspace-based reduction.
 *   Pass both NULL for non-deterministic backward using atomic adds.
 *   Passing only one NULL is an error (CUDNN_STATUS_BAD_PARAM).
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaGatBackward(cudaStream_t stream,
                       const cudnnGnnCscGraph_t *graph,
                       const void *gradOut,
                       const void *srcFeatures,
                       const void *dstFeatures,
                       const void *edgeFeatures,
                       const void *attnWeights,
                       const void *smScores,
                       const float *dropoutMask,
                       const float *gradAttention,
                       void *gradSrcFeatures,
                       void *gradDstFeatures,
                       void *gradEdgeFeatures,
                       void *gradWeights,
                       void *gradSmScores,
                       void *gradWspaceFeat,
                       void *gradWspaceWeights,
                       int dimNode,
                       int dimEdge,
                       const cudnnGnnMhaParams_t *params,
                       cudnnDataType_t dataType,
                       cudnnDataType_t gradDataType,
                       cudnnDataType_t gradWeightType);

/*
 * cudnnGnnMhaGatV2Forward
 *
 * GATv2-style multi-head attention forward, node-to-node (n2n), on a CSC-format
 * graph using NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * Unlike GAT, GATv2 forms an activated vector for each edge from the source,
 * destination, and optional edge features, then computes each attention logit
 * by taking its dot product with the per-head attention weights. Softmax and
 * optional dropout are applied before the source features are aggregated.
 *
 * Parameters:
 *   stream        - CUDA stream for kernel launch
 *   graph         - CSC graph descriptor; see cudnnGnnCscGraph_t
 *   srcFeatures   - input source features, device memory, [nSrcNodes * dimNode]
 *   dstFeatures   - input destination features, device memory, [nDstNodes * dimNode]
 *   edgeFeatures  - optional input edge features, device memory,
 *                   [nIndices * dimNode]. May be NULL. When graph->mapCscToCoo
 *                   is non-NULL, entries use the mapped edge ordering.
 *   attnWeights   - per-head attention weights, device memory, [dimNode]
 *   dropoutMask   - optional inverted-dropout factors, device memory,
 *                   [numHeads * nIndices] (float), head-major. May be NULL.
 *                   When graph->mapCscToCoo is non-NULL, entries use the same
 *                   edge ordering as edgeFeatures.
 *   output        - output features, device memory,
 *                   [nDstNodes * (concatHeads ? dimNode : dimHead)]
 *   smScores      - pre-softmax logits followed by normalized attention coefficients,
 *                   device memory, [2 * numHeads * nIndices]. ALWAYS float,
 *                   regardless of dataType. The second half can be exposed as the
 *                   attention result; multiply it by dropoutMask when non-NULL
 *                   to obtain the post-dropout coefficients used for aggregation.
 *                   When graph->mapCscToCoo is non-NULL, entries use the same
 *                   edge ordering as edgeFeatures.
 *   actScores     - activated per-edge vectors saved for backward, device memory,
 *                   [nIndices * dimNode]. When graph->mapCscToCoo is non-NULL,
 *                   entries use the same edge ordering as edgeFeatures.
 *   dimNode       - node feature dimension; must be a multiple of numHeads
 *   params        - multi-head attention parameters; see cudnnGnnMhaParams_t
 *   dataType      - element type of features/weights/output/actScores. Supported:
 *                   FLOAT, HALF, BFLOAT16.
 *
 * Note: dimHead = dimNode / numHeads is computed internally.
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaGatV2Forward(cudaStream_t stream,
                        const cudnnGnnCscGraph_t *graph,
                        const void *srcFeatures,
                        const void *dstFeatures,
                        const void *edgeFeatures,
                        const void *attnWeights,
                        const float *dropoutMask,
                        void *output,
                        void *smScores,
                        void *actScores,
                        int dimNode,
                        const cudnnGnnMhaParams_t *params,
                        cudnnDataType_t dataType);

/*
 * cudnnGnnMhaGatV2Backward
 *
 * GATv2-style multi-head attention backward, node-to-node (n2n), on a CSC-format
 * graph using NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, gradType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * Parameters:
 *   stream            - CUDA stream for kernel launch
 *   graph             - CSC graph descriptor; see cudnnGnnCscGraph_t.
 *                       For deterministic backward, graph.cscRevOffsets and
 *                       graph.mapRevToCoo must be non-NULL.
 *   gradOut           - upstream gradient, device memory,
 *                       [nDstNodes * (concatHeads ? dimNode : dimHead)] (DataT);
 *                       must match the shape of the forward output buffer
 *   srcFeatures       - saved forward source features,
 *                       [nSrcNodes * dimNode] (DataT)
 *   dstFeatures       - saved forward destination features,
 *                       [nDstNodes * dimNode] (DataT)
 *   edgeFeatures      - optional saved forward input edge features,
 *                       [nIndices * dimNode] (DataT). Must be NULL exactly when
 *                       gradEdgeFeatures is NULL. When graph->mapCscToCoo is
 *                       non-NULL, entries use the mapped edge ordering.
 *   attnWeights       - saved forward attention weights, [dimNode] (DataT)
 *   smScores          - saved forward softmax scores,
 *                       [2 * numHeads * nIndices] (float). When
 *                       graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures.
 *   actScores         - saved forward activated per-edge vectors,
 *                       [nIndices * dimNode] (DataT). When graph->mapCscToCoo
 *                       is non-NULL, entries use the same edge ordering as
 *                       edgeFeatures.
 *   dropoutMask       - optional inverted-dropout factors used by forward,
 *                       device memory, [numHeads * nIndices] (float), head-major.
 *                       May be NULL. When graph->mapCscToCoo is non-NULL, entries
 *                       use the same edge ordering as edgeFeatures.
 *   gradAttention     - optional gradient for returned post-dropout attention
 *                       coefficients, device memory, [numHeads * nIndices]
 *                       (float), head-major. May be NULL. When
 *                       graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures and smScores.
 *   gradSrcFeatures   - output source-feature gradient,
 *                       [nSrcNodes * dimNode] (GradT).
 *   gradDstFeatures   - output destination-feature gradient,
 *                       [nDstNodes * dimNode] (GradT).
 *                       Both are initialized internally; alias them for homogeneous input.
 *   gradEdgeFeatures  - optional output gradient w.r.t. edge features,
 *                       [nIndices * dimNode] (GradT). Must be NULL exactly when
 *                       edgeFeatures is NULL. Written directly by the kernel;
 *                       no caller initialization is required. When
 *                       graph->mapCscToCoo is non-NULL, entries use the same
 *                       edge ordering as edgeFeatures.
 *   gradWeights       - optional output gradient w.r.t. attention weights,
 *                       [dimNode] (GradT). May be NULL. Initialized internally
 *                       before accumulation when requested.
 *   gradSmScores      - output gradient w.r.t. softmax scores,
 *                       [2 * numHeads * nIndices] (float). Always written by the
 *                       kernel; must be non-NULL. When graph->mapCscToCoo is
 *                       non-NULL, entries use the same edge ordering as
 *                       edgeFeatures and smScores.
 *   gradWspaceFeat    - workspace for deterministic node-feature gradient
 *                       reduction, [nIndices * dimNode] (GradT). NULL for
 *                       non-deterministic backward. Initialized internally.
 *   gradWspaceWeights - workspace for deterministic weight-gradient reduction,
 *                       [nDstNodes * dimNode] (GradT). NULL for non-deterministic
 *                       backward. No caller initialization is required.
 *   dimNode           - node feature dimension; must equal the forward dimNode
 *   params            - multi-head attention parameters; must match the forward call
 *   dataType          - element type of forward features/weights (DataT). Supported:
 *                       FLOAT, HALF, BFLOAT16.
 *   gradType          - shared element type for feature, edge, weight, and workspace
 *                       gradients (GradT). Supported: FLOAT, HALF, BFLOAT16;
 *                       must match dataType or be FLOAT.
 *
 * Deterministic vs non-deterministic backward:
 *   Pass both gradWspaceFeat and gradWspaceWeights non-NULL (and
 *   graph.cscRevOffsets and graph.mapRevToCoo non-NULL) to enable deterministic
 *   backward using workspace-based reduction.
 *   Pass both workspaces NULL for non-deterministic backward using atomic adds.
 *   Passing only one NULL is an error (CUDNN_STATUS_BAD_PARAM).
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaGatV2Backward(cudaStream_t stream,
                         const cudnnGnnCscGraph_t *graph,
                         const void *gradOut,
                         const void *srcFeatures,
                         const void *dstFeatures,
                         const void *edgeFeatures,
                         const void *attnWeights,
                         const void *smScores,
                         const void *actScores,
                         const float *dropoutMask,
                         const float *gradAttention,
                         void *gradSrcFeatures,
                         void *gradDstFeatures,
                         void *gradEdgeFeatures,
                         void *gradWeights,
                         void *gradSmScores,
                         void *gradWspaceFeat,
                         void *gradWspaceWeights,
                         int dimNode,
                         const cudnnGnnMhaParams_t *params,
                         cudnnDataType_t dataType,
                         cudnnDataType_t gradType);

/*
 * cudnnGnnMhaSimpleForward
 *
 * Scaled dot-product multi-head attention, node-to-node (n2n), on a CSC-format
 * graph using NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices.
 *
 * For each CSC edge src -> dst and attention head, computes
 *
 *   score = dot(query[dst], key[src] + edge[edge])
 *   score = scoreWeight[head, edge] * score                 (when supplied)
 *   score = score / sqrt(dimHead)                           (when normByDim is 1)
 *   score = score + scoreBias[head, edge]                   (when supplied)
 *
 * applies softmax over the source neighbors of each destination node, applies
 * dropoutMask to the normalized coefficients for aggregation when supplied,
 * and aggregates value[src] + edge[edge]. params->activation must be
 * CUDNN_GNN_ACT_LINEAR; other activation modes are not supported.
 *
 * Edge ordering:
 *   edgeFeatures, dropoutMask, and smScores use the mapped edge ordering when
 *   graph->mapCscToCoo is non-NULL. scoreBias and scoreWeight always use direct
 *   CSC edge ordering; mapCscToCoo is not applied to them.
 *
 * Parameters:
 *   stream         - CUDA stream for kernel launch
 *   graph          - CSC graph descriptor; see cudnnGnnCscGraph_t
 *   keyFeatures    - input source-node keys, device memory,
 *                    [nSrcNodes * dimNode] (DataT)
 *   queryFeatures  - input destination-node queries, device memory,
 *                    [nDstNodes * dimNode] (DataT)
 *   valueFeatures  - input source-node values, device memory,
 *                    [nSrcNodes * dimNode] (DataT)
 *   edgeFeatures   - optional input edge features, device memory,
 *                    [nIndices * dimNode] (DataT). May be NULL. When
 *                    graph->mapCscToCoo is non-NULL, entries use the mapped
 *                    edge ordering.
 *   scoreBias      - optional additive per-head edge bias, device memory,
 *                    [numHeads * nIndices] (float), head-major and in direct
 *                    CSC edge ordering. May be NULL.
 *   scoreWeight    - optional multiplicative per-head edge weight, device memory,
 *                    [numHeads * nIndices] (float), head-major and in direct
 *                    CSC edge ordering. May be NULL.
 *   dropoutMask    - optional inverted-dropout factors for normalized attention,
 *                    device memory, [numHeads * nIndices] (float), head-major.
 *                    Each caller-generated factor is 0 for a dropped coefficient
 *                    or 1 / (1 - dropoutProbability) for a retained coefficient;
 *                    the backend does not generate random values. May be NULL,
 *                    which is equivalent to all factors being 1. Uses the same
 *                    mapped edge ordering as edgeFeatures.
 *   output         - output features, device memory,
 *                    [nDstNodes * (concatHeads ? dimNode : dimHead)] (DataT)
 *   smScores       - saved score values, device memory, head-major and in the
 *                    same mapped edge ordering as edgeFeatures. Always float.
 *                    The first [numHeads * nIndices] elements contain the
 *                    final pre-softmax logits. The second equally sized region
 *                    contains the normalized pre-dropout attention coefficients
 *                    and may be exposed as the returned attention result with
 *                    backend shape [numHeads, nIndices]. When
 *                    scoreWeight is non-NULL, a third equally sized region
 *                    contains the unweighted dot-product logits required by
 *                    backward. The caller must therefore allocate
 *                    [(scoreWeight ? 3 : 2) * numHeads * nIndices] elements.
 *   dimNode        - node and edge feature dimension; must be positive and a
 *                    multiple of params->numHeads
 *   normByDim      - bool: scale logits by 1/sqrt(dimHead) (1) or not (0)
 *   params         - multi-head attention parameters; numHeads must be positive,
 *                    concatHeads must be 0 or 1, and activation must be LINEAR
 *   dataType       - element type of feature and output arrays (DataT). Supported:
 *                    FLOAT, HALF, BFLOAT16. Score arrays are always FLOAT.
 *
 * Note: dimHead = dimNode / numHeads is computed internally.
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaSimpleForward(cudaStream_t stream,
                         const cudnnGnnCscGraph_t *graph,
                         const void *keyFeatures,
                         const void *queryFeatures,
                         const void *valueFeatures,
                         const void *edgeFeatures,
                         const float *scoreBias,
                         const float *scoreWeight,
                         const float *dropoutMask,
                         void *output,
                         void *smScores,
                         int dimNode,
                         int normByDim,
                         const cudnnGnnMhaParams_t *params,
                         cudnnDataType_t dataType);

/*
 * cudnnGnnMhaSimpleBackward
 *
 * Backward operation for cudnnGnnMhaSimpleForward on a CSC-format graph using
 * NVRTC-compiled kernels (JIT-compiled on first call per
 * (dataType, gradType, idxType), cached thereafter).
 *
 * Requires SM 8.0 (Ampere) or later. Returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
 * on older devices. params and normByDim must match the forward call, and
 * params->activation must be CUDNN_GNN_ACT_LINEAR.
 *
 * Edge ordering:
 *   edgeFeatures, smScores, dropoutMask, gradAttention, gradEdgeFeatures, and
 *   gradSmScores use the mapped edge ordering when graph->mapCscToCoo is
 *   non-NULL. scoreWeight, gradScoreBias, and gradScoreWeight always use direct
 *   CSC edge ordering; mapCscToCoo is not applied to them.
 *
 * Parameters:
 *   stream             - CUDA stream for kernel launch
 *   graph              - CSC graph descriptor; see cudnnGnnCscGraph_t. When
 *                        gradWorkspace is non-NULL, graph->cscRevOffsets and
 *                        graph->mapRevToCoo must also be non-NULL.
 *   gradOutput         - upstream output gradient, device memory,
 *                        [nDstNodes * (concatHeads ? dimNode : dimHead)] (DataT);
 *                        must match the shape of the forward output
 *   keyFeatures        - saved forward source-node keys,
 *                        [nSrcNodes * dimNode] (DataT)
 *   queryFeatures      - saved forward destination-node queries,
 *                        [nDstNodes * dimNode] (DataT)
 *   valueFeatures      - saved forward source-node values,
 *                        [nSrcNodes * dimNode] (DataT)
 *   edgeFeatures       - optional saved forward edge features,
 *                        [nIndices * dimNode] (DataT). May be NULL. When
 *                        graph->mapCscToCoo is non-NULL, entries use the mapped
 *                        edge ordering.
 *   scoreWeight        - optional saved forward multiplicative score weights,
 *                        [numHeads * nIndices] (float), head-major and in direct
 *                        CSC edge ordering. Must be the same values supplied to
 *                        forward; NULL when forward did not use scoreWeight.
 *   smScores           - saved forward score values, always float and in the
 *                        same mapped edge ordering as edgeFeatures. Contains
 *                        [(scoreWeight ? 3 : 2) * numHeads * nIndices] elements
 *                        with the region layout described by forward.
 *   dropoutMask        - optional inverted-dropout factors used by forward,
 *                        device memory, [numHeads * nIndices] (float), head-major.
 *                        Each factor is 0 or 1 / (1 - dropoutProbability). May be
 *                        NULL and must match the forward call. Uses the same mapped
 *                        edge ordering as smScores.
 *   gradAttention      - optional upstream gradient for the normalized pre-dropout
 *                        attention coefficients in smScores region 1, device memory,
 *                        [numHeads * nIndices] (float), head-major. May be NULL.
 *                        Uses the same mapped edge ordering as smScores and
 *                        edgeFeatures.
 *   gradKeyFeatures    - output source-node key gradient,
 *                        [nSrcNodes * dimNode] (GradT)
 *   gradQueryFeatures  - output destination-node query gradient,
 *                        [nDstNodes * dimNode] (GradT)
 *   gradValueFeatures  - output source-node value gradient,
 *                        [nSrcNodes * dimNode] (GradT). All three node-feature
 *                        gradient outputs are required and initialized internally.
 *   gradEdgeFeatures   - optional output edge-feature gradient,
 *                        [nIndices * dimNode] (GradT). Must be NULL when
 *                        edgeFeatures is NULL; may be NULL to skip this gradient
 *                        when edgeFeatures is non-NULL. Initialized internally.
 *                        When graph->mapCscToCoo is non-NULL, entries use the
 *                        same mapped edge ordering as edgeFeatures.
 *   gradWorkspace      - optional workspace for deterministic key/value gradient
 *                        reduction, [2 * nIndices * dimNode] (GradT). Pass NULL
 *                        for non-deterministic atomic accumulation. Initialized
 *                        internally when supplied.
 *   gradSmScores       - output gradients for all saved score regions, always
 *                        float, head-major, and in the same mapped edge ordering
 *                        as smScores. Must contain
 *                        [(scoreWeight ? 3 : 2) * numHeads * nIndices] elements
 *                        and must be non-NULL. Written by the kernel; no caller
 *                        initialization is required.
 *   gradScoreBias      - optional output additive-bias gradient,
 *                        [numHeads * nIndices] (float), head-major and in direct
 *                        CSC edge ordering. May be NULL.
 *   gradScoreWeight    - optional output multiplicative-weight gradient,
 *                        [numHeads * nIndices] (float), head-major and in direct
 *                        CSC edge ordering. May be NULL, but may only be requested
 *                        when scoreWeight is non-NULL.
 *   dimNode            - node and edge feature dimension; must equal the forward
 *                        dimNode and be a multiple of params->numHeads
 *   normByDim          - bool: must match the forward call
 *   params             - multi-head attention parameters; must match the forward call
 *   dataType           - element type of saved forward features and gradOutput
 *                        (DataT). Supported: FLOAT, HALF, BFLOAT16.
 *   gradType           - element type of feature gradients and gradWorkspace
 *                        (GradT). Supported: FLOAT, HALF, BFLOAT16; must match
 *                        dataType or be FLOAT. Score gradients are always FLOAT.
 *
 * Deterministic vs non-deterministic backward:
 *   Pass gradWorkspace non-NULL (and graph->cscRevOffsets and
 *   graph->mapRevToCoo non-NULL) to use deterministic workspace-based reduction
 *   for key and value gradients. Pass gradWorkspace NULL to use non-deterministic
 *   atomic accumulation.
 */
cudnnStatus_t CUDNNWINAPI
cudnnGnnMhaSimpleBackward(cudaStream_t stream,
                          const cudnnGnnCscGraph_t *graph,
                          const void *gradOutput,
                          const void *keyFeatures,
                          const void *queryFeatures,
                          const void *valueFeatures,
                          const void *edgeFeatures,
                          const float *scoreWeight,
                          const void *smScores,
                          const float *dropoutMask,
                          const float *gradAttention,
                          void *gradKeyFeatures,
                          void *gradQueryFeatures,
                          void *gradValueFeatures,
                          void *gradEdgeFeatures,
                          void *gradWorkspace,
                          void *gradSmScores,
                          void *gradScoreBias,
                          void *gradScoreWeight,
                          int dimNode,
                          int normByDim,
                          const cudnnGnnMhaParams_t *params,
                          cudnnDataType_t dataType,
                          cudnnDataType_t gradType);

#if defined(__cplusplus)
}
#endif

#endif /* CUDNN_GNN_OPS_H_ */
