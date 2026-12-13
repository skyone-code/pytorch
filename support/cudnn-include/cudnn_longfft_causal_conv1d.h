#ifndef NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_H
#define NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_H

#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* cuDNN 9.28.1 LongFFT causal Conv1d FP32 subset for sm_86. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLongFFTCausalConv1dGetBufferSizes(
    int batch, int dim, int seqLen, int kernelSize, cudnnDataType_t dataType,
    size_t *workspaceSizeInBytes, size_t *reserveSpaceSizeInBytes);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnLongFFTCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, void *y,
    int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType, void *workspace, size_t workspaceSizeInBytes,
    void *reserveSpace, size_t reserveSpaceSizeInBytes);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnLongFFTCausalConv1dBackward(
    cudaStream_t stream, const void *dy, void *dx, void *dweight,
    int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType, void *workspace, size_t workspaceSizeInBytes,
    void *reserveSpace, size_t reserveSpaceSizeInBytes);

#if defined(__cplusplus)
}
#endif

#endif
