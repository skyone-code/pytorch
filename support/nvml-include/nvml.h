/*
 * Build-time NVML stand-in for the NVK CUDA stack on macOS.
 *
 * PyTorch's c10/cuda/driver_api.h declares the NVML entry points it resolves
 * through dlopen("libnvidia-ml.so.1"), and a few files name the types those
 * prototypes use (nvmlDevice_t, nvmlPciInfo_t, nvmlProcessInfo_v1_t,
 * nvmlIntNvLinkDeviceType_t). macOS ships no NVML and neither does the driver
 * bundle, so dlopen always fails at run time and the callers keep their
 * fallbacks; only the declarations have to compile and stay faithful to
 * NVIDIA's header so that the decltype-based casts in driver_api.h agree with
 * the real ABI.
 *
 * This is not a redistributed NVIDIA header and is not part of any shipped
 * bundle.
 */
#ifndef NVK_BUILD_NVML_H
#define NVK_BUILD_NVML_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVML_DEVICE_PCI_BUS_ID_FMT "%08x:%02x:%02x.0"

typedef enum nvmlReturn_enum {
  NVML_SUCCESS = 0,
  NVML_ERROR_UNINITIALIZED = 1,
  NVML_ERROR_INVALID_ARGUMENT = 2,
  NVML_ERROR_NOT_SUPPORTED = 3,
  NVML_ERROR_NO_PERMISSION = 4,
  NVML_ERROR_ALREADY_INITIALIZED = 5,
  NVML_ERROR_NOT_FOUND = 6,
  NVML_ERROR_INSUFFICIENT_SIZE = 7,
  NVML_ERROR_INSUFFICIENT_POWER = 8,
  NVML_ERROR_TIMEOUT = 12,
  NVML_ERROR_DRIVER_NOT_LOADED = 13,
  NVML_ERROR_UNKNOWN = 999
} nvmlReturn_t;

typedef struct nvmlDevice_st *nvmlDevice_t;

typedef enum nvmlBrandType_enum {
  NVML_BRAND_UNKNOWN = 0,
  NVML_BRAND_QUADRO = 1,
  NVML_BRAND_TESLA = 2,
  NVML_BRAND_NVS = 3,
  NVML_BRAND_GRID = 4,
  NVML_BRAND_GEFORCE = 5,
  NVML_BRAND_TITAN = 6,
  NVML_BRAND_NVIDIA_VAPPS = 7,
  NVML_BRAND_NVIDIA_VPC = 8,
  NVML_BRAND_NVIDIA_VCS = 9,
  NVML_BRAND_NVIDIA_VWS = 10,
  NVML_BRAND_NVIDIA_CLOUD_GAMING = 11,
  NVML_BRAND_QUADRO_RTX = 12,
  NVML_BRAND_NVIDIA_RTX = 13,
  NVML_BRAND_NVIDIA = 14,
  NVML_BRAND_GEFORCE_RTX = 15,
  NVML_BRAND_TITAN_RTX = 16,
  NVML_BRAND_COUNT
} nvmlBrandType_t;

typedef struct nvmlPciInfo_st {
  char busIdLegacy[16];
  unsigned int domain;
  unsigned int bus;
  unsigned int device;
  unsigned int pciDeviceId;
  unsigned int pciSubSystemId;
  char busId[32];
} nvmlPciInfo_t;

typedef struct nvmlProcessInfo_v1_st {
  nvmlDevice_t device;
  unsigned int pid;
  unsigned long long usedGpuMemory;
} nvmlProcessInfo_v1_t;

typedef struct nvmlProcessInfo_v2_st {
  nvmlDevice_t device;
  unsigned int pid;
  unsigned long long usedGpuMemory;
  unsigned int gpuInstanceId;
  unsigned int computeInstanceId;
} nvmlProcessInfo_v2_t;

typedef nvmlProcessInfo_v1_t nvmlProcessInfo_t;

typedef enum nvmlNvLinkDeviceType_enum {
  NVML_NVLINK_DEVICE_TYPE_UNKNOWN = 0x00,
  NVML_NVLINK_DEVICE_TYPE_GPU = 0x01,
  NVML_NVLINK_DEVICE_TYPE_IBMNPU = 0x02,
  NVML_NVLINK_DEVICE_TYPE_SWITCH = 0x03
} nvmlNvLinkDeviceType_t;

/* PyTorch 2.8 names this type the older way; the two are the same enum. */
typedef nvmlNvLinkDeviceType_t nvmlIntNvLinkDeviceType_t;

nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId,
                                              nvmlDevice_t *device);
nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t *type);
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device,
                                                  unsigned int *infoCount,
                                                  nvmlProcessInfo_t *infos);
nvmlReturn_t nvmlDeviceGetNvLinkRemoteDeviceType(
    nvmlDevice_t device, unsigned int link,
    nvmlIntNvLinkDeviceType_t *pType);
nvmlReturn_t nvmlDeviceGetNvLinkRemotePciInfo_v2(nvmlDevice_t device,
                                                 unsigned int link,
                                                 nvmlPciInfo_t *pci);
nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int *cudaDriverVersion);

#ifdef __cplusplus
}
#endif

#endif /* NVK_BUILD_NVML_H */
