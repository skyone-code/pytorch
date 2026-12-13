# Clang's stock Darwin CUDA link rule requests an nvlink/offload-link phase.
# NVK objects already contain a complete sm_86 fatbinary, so use the Darwin
# host linker for executables, dylibs, and loadable modules.
if(DEFINED ENV{NVK_CUDA_COMPILE_OBJECT} AND
   NOT "$ENV{NVK_CUDA_COMPILE_OBJECT}" STREQUAL "")
  set(_nvk_cuda_compile_object "$ENV{NVK_CUDA_COMPILE_OBJECT}")
elseif(DEFINED ENV{CUDA_SDK} AND NOT "$ENV{CUDA_SDK}" STREQUAL "")
  set(_nvk_cuda_compile_object "$ENV{CUDA_SDK}/bin/compile-cu-object")
else()
  message(FATAL_ERROR
    "Set NVK_CUDA_COMPILE_OBJECT or CUDA_SDK for the NVK CUDA compiler rule")
endif()
if(NOT EXISTS "${_nvk_cuda_compile_object}")
  message(FATAL_ERROR "CUDA object wrapper not found: ${_nvk_cuda_compile_object}")
endif()

if(DEFINED ENV{NVK_CUDA_HOST_CXX} AND
   NOT "$ENV{NVK_CUDA_HOST_CXX}" STREQUAL "")
  set(_nvk_cuda_host_cxx "$ENV{NVK_CUDA_HOST_CXX}")
else()
  set(_nvk_cuda_host_cxx "${CMAKE_CXX_COMPILER}")
endif()

if(DEFINED ENV{MACOS_SYSROOT} AND NOT "$ENV{MACOS_SYSROOT}" STREQUAL "")
  set(_nvk_cuda_sysroot "$ENV{MACOS_SYSROOT}")
else()
  set(_nvk_cuda_sysroot "${CMAKE_OSX_SYSROOT}")
endif()
if(NOT _nvk_cuda_sysroot)
  message(FATAL_ERROR "Set MACOS_SYSROOT for the Darwin CUDA host link rule")
endif()
if(DEFINED ENV{NVK_CUDA_HOST_ABI_COMPAT_VERSION} AND
   NOT "$ENV{NVK_CUDA_HOST_ABI_COMPAT_VERSION}" STREQUAL "")
  set(_nvk_cuda_host_abi_compat_version
    "$ENV{NVK_CUDA_HOST_ABI_COMPAT_VERSION}")
else()
  # The host frontend in current Apple Clang uses Clang 17's Itanium ABI
  # mangling for dependent SFINAE parameters.
  set(_nvk_cuda_host_abi_compat_version "17")
endif()

set(CMAKE_CUDA_COMPILE_OBJECT
  "\"${CMAKE_COMMAND}\" -E env \"NVK_CUDA_HOST_ABI_COMPAT_VERSION=${_nvk_cuda_host_abi_compat_version}\" \"${_nvk_cuda_compile_object}\" <DEFINES> <INCLUDES> <FLAGS> -x cuda -c <SOURCE> -o <OBJECT>")

# Clang fatbin wrappers contain rebased pointers in __NV_CUDA.
# Ordinary Mach-O rebases allow dyld to initialize those pointers in dylibs.
set(_nvk_cuda_host_rebase "-Wl,-no_fixup_chains")

set(CMAKE_CUDA_LINK_EXECUTABLE
  "\"${_nvk_cuda_host_cxx}\" -isysroot \"${_nvk_cuda_sysroot}\" ${_nvk_cuda_host_rebase} <LINK_FLAGS> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>")

# CMake 4.5.1's generic CUDA platform flags are ELF-style on this Darwin
# Clang path. Restore the macOS dylib and bundle flags used by Darwin C/C++.
set(CMAKE_SHARED_LIBRARY_CREATE_CUDA_FLAGS
  "-dynamiclib -Wl,-headerpad_max_install_names")
set(CMAKE_SHARED_MODULE_CREATE_CUDA_FLAGS
  "-bundle -Wl,-headerpad_max_install_names")

set(CMAKE_CUDA_CREATE_SHARED_LIBRARY
  "\"${_nvk_cuda_host_cxx}\" -isysroot \"${_nvk_cuda_sysroot}\" ${_nvk_cuda_host_rebase} <CMAKE_SHARED_LIBRARY_CUDA_FLAGS> <LANGUAGE_COMPILE_FLAGS> <LINK_FLAGS> -o <TARGET> <SONAME_FLAG> <TARGET_INSTALLNAME_DIR><TARGET_SONAME> <OBJECTS> <LINK_LIBRARIES>")
set(CMAKE_CUDA_CREATE_SHARED_MODULE
  "\"${_nvk_cuda_host_cxx}\" -isysroot \"${_nvk_cuda_sysroot}\" ${_nvk_cuda_host_rebase} <CMAKE_SHARED_MODULE_CUDA_FLAGS> <LANGUAGE_COMPILE_FLAGS> <LINK_FLAGS> -o <TARGET> <OBJECTS> <LINK_LIBRARIES>")

set(CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT "NONE")
