#ifndef NVK_CUDNN_COMPAT_CUDNN_ATTN_H
#define NVK_CUDNN_COMPAT_CUDNN_ATTN_H

#include "cudnn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Legacy cuDNN 9.28.1 multi-head attention descriptor/query API subset.
 * Weight queries use a deterministic Q,K,V,O then Q,K,V,O-bias row-major
 * layout. NVIDIA's private weight-buffer layout may vary by configuration;
 * callers must use this library's query API instead of assuming NVIDIA offsets.
 * Projection-disabled weight kinds and bias kinds when biases are disabled
 * currently return CUDNN_STATUS_NOT_SUPPORTED. */
struct cudnnAttnStruct;
typedef struct cudnnAttnStruct *cudnnAttnDescriptor_t;

#define CUDNN_ATTN_QUERYMAP_ALL_TO_ONE 0U
#define CUDNN_ATTN_QUERYMAP_ONE_TO_ONE (1U << 0)
#define CUDNN_ATTN_DISABLE_PROJ_BIASES 0U
#define CUDNN_ATTN_ENABLE_PROJ_BIASES (1U << 1)

typedef enum {
  CUDNN_MH_ATTN_Q_WEIGHTS = 0,
  CUDNN_MH_ATTN_K_WEIGHTS = 1,
  CUDNN_MH_ATTN_V_WEIGHTS = 2,
  CUDNN_MH_ATTN_O_WEIGHTS = 3,
  CUDNN_MH_ATTN_Q_BIASES = 4,
  CUDNN_MH_ATTN_K_BIASES = 5,
  CUDNN_MH_ATTN_V_BIASES = 6,
  CUDNN_MH_ATTN_O_BIASES = 7
} cudnnMultiHeadAttnWeightKind_t;

#define CUDNN_ATTN_WKIND_COUNT 8

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateAttnDescriptor(cudnnAttnDescriptor_t *attn_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyAttnDescriptor(cudnnAttnDescriptor_t attn_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetAttnDescriptor(cudnnAttnDescriptor_t attn_desc, unsigned attn_mode,
                       int n_heads, double sm_scaler,
                       cudnnDataType_t data_type,
                       cudnnDataType_t compute_prec,
                       cudnnMathType_t math_type,
                       cudnnDropoutDescriptor_t attn_dropout_desc,
                       cudnnDropoutDescriptor_t post_dropout_desc, int q_size,
                       int k_size, int v_size, int q_proj_size,
                       int k_proj_size, int v_proj_size, int o_proj_size,
                       int qo_max_seq_length, int kv_max_seq_length,
                       int max_batch_size, int max_beam_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetAttnDescriptor(cudnnAttnDescriptor_t attn_desc,
                       unsigned *attn_mode, int *n_heads, double *sm_scaler,
                       cudnnDataType_t *data_type,
                       cudnnDataType_t *compute_prec,
                       cudnnMathType_t *math_type,
                       cudnnDropoutDescriptor_t *attn_dropout_desc,
                       cudnnDropoutDescriptor_t *post_dropout_desc,
                       int *q_size, int *k_size, int *v_size, int *q_proj_size,
                       int *k_proj_size, int *v_proj_size, int *o_proj_size,
                       int *qo_max_seq_length, int *kv_max_seq_length,
                       int *max_batch_size, int *max_beam_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetMultiHeadAttnBuffers(cudnnHandle_t handle,
                             const cudnnAttnDescriptor_t attn_desc,
                             size_t *weight_size_in_bytes,
                             size_t *work_space_size_in_bytes,
                             size_t *reserve_space_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetMultiHeadAttnWeights(cudnnHandle_t handle,
                             const cudnnAttnDescriptor_t attn_desc,
                             cudnnMultiHeadAttnWeightKind_t weight_kind,
                             size_t weight_size_in_bytes, const void *weights,
                             cudnnTensorDescriptor_t weight_desc,
                             void **weight_address);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnForward(cudnnHandle_t handle,
                          const cudnnAttnDescriptor_t attn_desc, int curr_idx,
                          const int lo_window_idx[],
                          const int hi_window_idx[],
                          const int dev_seq_lengths_qo[],
                          const int dev_seq_lengths_kv[],
                          const cudnnSeqDataDescriptor_t q_desc,
                          const void *queries, const void *residuals,
                          const cudnnSeqDataDescriptor_t k_desc,
                          const void *keys,
                          const cudnnSeqDataDescriptor_t v_desc,
                          const void *values,
                          const cudnnSeqDataDescriptor_t o_desc, void *out,
                          size_t weight_size_in_bytes, const void *weights,
                          size_t work_space_size_in_bytes, void *work_space,
                          size_t reserve_space_size_in_bytes,
                          void *reserve_space);

/* Scoped FP32 training subset. Training supports beam size one, full-sequence
 * currIdx < 0, no dropout, no Q/K/V projection, and enabled O projection.
 * O weights and optional O bias receive real gradients. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnBackwardData(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc,
    const int lo_window_idx[], const int hi_window_idx[],
    const int dev_seq_lengths_dqdo[], const int dev_seq_lengths_dkdv[],
    const cudnnSeqDataDescriptor_t dout_desc, const void *dout,
    const cudnnSeqDataDescriptor_t dqueries_desc, void *dqueries,
    const void *queries, const cudnnSeqDataDescriptor_t dkeys_desc,
    void *dkeys, const void *keys, const cudnnSeqDataDescriptor_t dvalues_desc,
    void *dvalues, const void *values, size_t weight_size_in_bytes,
    const void *weights, size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMultiHeadAttnBackwardWeights(
    cudnnHandle_t handle, const cudnnAttnDescriptor_t attn_desc,
    cudnnWgradMode_t add_grad, const cudnnSeqDataDescriptor_t q_desc,
    const void *queries, const cudnnSeqDataDescriptor_t k_desc,
    const void *keys, const cudnnSeqDataDescriptor_t v_desc,
    const void *values, const cudnnSeqDataDescriptor_t dout_desc,
    const void *dout, size_t weight_size_in_bytes, const void *weights,
    void *dweights, size_t work_space_size_in_bytes, void *work_space,
    size_t reserve_space_size_in_bytes, void *reserve_space);

/* Pass NULL for reserve_space_size_in_bytes to query inference buffers;
 * provide it to query the supported training reserve. Both paths report zero
 * external workspace. The training reserve is an implementation-defined,
 * 16-byte-aligned buffer sized
 * by the query API. BackwardData and BackwardWeights must use the same reserve,
 * stream, descriptors, inputs, weights, and sequence-length pointers from the
 * matching training forward. This scoped subset requires packed
 * [TIME,BATCH,BEAM,VECT] descriptors with beam size one, full-sequence
 * currIdx < 0, FP32/no-dropout, identity Q/K/V, enabled O projection, and a
 * single BackwardData then BackwardWeights chain per reserve. For a forward
 * residual path, the caller must add dout to dqueries after BackwardData. */

#ifdef __cplusplus
}
#endif

#endif
