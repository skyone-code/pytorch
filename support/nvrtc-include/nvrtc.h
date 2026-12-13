#ifndef __NVRTC_H__
#define __NVRTC_H__

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
    NVRTC_ERROR_TIME_FILE_WRITE_FAILED = 12,
    NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED = 13,
    NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED = 14,
    NVRTC_ERROR_PCH_CREATE = 15,
    NVRTC_ERROR_CANCELLED = 16
} nvrtcResult;

typedef struct _nvrtcProgram *nvrtcProgram;

const char *nvrtcGetErrorString(nvrtcResult result);
nvrtcResult nvrtcVersion(int *major, int *minor);
nvrtcResult nvrtcGetNumSupportedArchs(int *numArchs);
nvrtcResult nvrtcGetSupportedArchs(int *supportedArchs);
nvrtcResult nvrtcCreateProgram(nvrtcProgram *prog,
                               const char *src,
                               const char *name,
                               int numHeaders,
                               const char * const *headers,
                               const char * const *includeNames);
nvrtcResult nvrtcDestroyProgram(nvrtcProgram *prog);
nvrtcResult nvrtcCompileProgram(nvrtcProgram prog,
                                int numOptions,
                                const char * const *options);
nvrtcResult nvrtcAddNameExpression(nvrtcProgram prog,
                                   const char * const name_expression);
nvrtcResult nvrtcGetLoweredName(nvrtcProgram prog,
                                const char * const name_expression,
                                const char **lowered_name);
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog, size_t *logSizeRet);
nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog, char *log);
nvrtcResult nvrtcGetPTXSize(nvrtcProgram prog, size_t *ptxSizeRet);
nvrtcResult nvrtcGetPTX(nvrtcProgram prog, char *ptx);
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram prog, size_t *cubinSizeRet);
nvrtcResult nvrtcGetCUBIN(nvrtcProgram prog, char *cubin);
/* Deprecated CUDA 12.9 aliases retained for ABI compatibility. */
nvrtcResult nvrtcGetNVVMSize(nvrtcProgram prog, size_t *nvvmSizeRet);
nvrtcResult nvrtcGetNVVM(nvrtcProgram prog, char *nvvm);
nvrtcResult nvrtcGetLTOIRSize(nvrtcProgram prog, size_t *LTOIRSizeRet);
nvrtcResult nvrtcGetLTOIR(nvrtcProgram prog, char *LTOIR);
nvrtcResult nvrtcGetOptiXIRSize(nvrtcProgram prog, size_t *optixirSizeRet);
nvrtcResult nvrtcGetOptiXIR(nvrtcProgram prog, char *optixir);

/* CUDA 12.9 PCH state queries tied to the preceding compilation. */
nvrtcResult nvrtcGetPCHCreateStatus(nvrtcProgram prog);
nvrtcResult nvrtcGetPCHHeapSizeRequired(nvrtcProgram prog, size_t *size);

/* CUDA 12.9 process-wide PCH heap policy. */
nvrtcResult nvrtcGetPCHHeapSize(size_t *size);
nvrtcResult nvrtcSetPCHHeapSize(size_t size);

/* Register a compiler callback that can interrupt an in-flight compilation. */
nvrtcResult nvrtcSetFlowCallback(nvrtcProgram prog,
                                 int (*callback)(void *, void *),
                                 void *payload);

#ifdef __cplusplus
}
#endif

#if defined(__cplusplus) && defined(NVRTC_GET_TYPE_NAME) && \
    NVRTC_GET_TYPE_NAME
#if defined(__clang__) || defined(__GNUC__)
#include <cxxabi.h>
#include <cstdlib>
#include <string>
#include <typeinfo>

template <typename T> struct __nvrtcGetTypeName_helper_t {};

inline nvrtcResult nvrtcGetTypeName(const std::type_info &type,
                                    std::string *result)
{
    if (!result)
        return NVRTC_ERROR_INTERNAL_ERROR;
    int status = 0;
    char *demangled = abi::__cxa_demangle(type.name(), nullptr, nullptr,
                                          &status);
    if (status != 0 || !demangled) {
        std::free(demangled);
        return NVRTC_ERROR_INTERNAL_ERROR;
    }
    result->assign(demangled);
    std::free(demangled);
    return NVRTC_SUCCESS;
}

template <typename T>
inline nvrtcResult nvrtcGetTypeName(std::string *result)
{
    if (!result)
        return NVRTC_ERROR_INTERNAL_ERROR;
    nvrtcResult status = nvrtcGetTypeName(
        typeid(__nvrtcGetTypeName_helper_t<T>), result);
    if (status != NVRTC_SUCCESS)
        return status;

    const std::string representation = *result;
    const std::string helper = "__nvrtcGetTypeName_helper_t";
    std::size_t begin = representation.find(helper);
    if (begin != std::string::npos)
        begin = representation.find('<', begin + helper.size());
    std::size_t end = representation.find_last_of('>');
    if (begin == std::string::npos || end == std::string::npos ||
        end <= begin)
        return NVRTC_ERROR_INTERNAL_ERROR;
    *result = representation.substr(begin + 1u, end - begin - 1u);
    return NVRTC_SUCCESS;
}
#else
#error "NVRTC_GET_TYPE_NAME requires a compiler with the C++ ABI demangler"
#endif
#endif

#endif
