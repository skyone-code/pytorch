#ifndef NVK_CUDNN_FFT_CAUSAL_CONV1D_H
#define NVK_CUDNN_FFT_CAUSAL_CONV1D_H

#include <cuda_runtime_api.h>
#include <cudnn.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* cuDNN 9.28.1 medium FFT causal-convolution forward ABI. Supported storage
 * types are FP32, FP64, FP16, and BF16; FP16/BF16 convert through FP32 FFTs. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFFTCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, void *y,
    int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType);

#if defined(__cplusplus)
}
#endif

#endif
