#ifndef NVK_CUDNN_FFT_CAUSAL_CONV1D_BACKWARD_H
#define NVK_CUDNN_FFT_CAUSAL_CONV1D_BACKWARD_H

#include <cuda_runtime_api.h>
#include <cudnn.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* cuDNN 9.28.1 medium FFT causal-convolution backward ABI. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFFTCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *dy,
    void *dx, void *dweight, int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType);

#if defined(__cplusplus)
}
#endif

#endif
