# Standalone builds can use the repo's existing vcpkg packages without a toolchain.
set(_voice_triplet "${VCPKG_TARGET_TRIPLET}")
if(NOT _voice_triplet)
    if(WIN32)
        set(_voice_triplet x64-windows)
    elseif(APPLE)
        set(_voice_arch "${CMAKE_OSX_ARCHITECTURES}")
        if(NOT _voice_arch)
            set(_voice_arch "${CMAKE_SYSTEM_PROCESSOR}")
        endif()
        if(_voice_arch STREQUAL "arm64")
            set(_voice_triplet arm64-osx)
        elseif(_voice_arch STREQUAL "x86_64")
            set(_voice_triplet x64-osx)
        endif()
    endif()
endif()

set(_voice_package_hints)
if(_voice_triplet)
    if(VCPKG_INSTALLED_DIR)
        list(APPEND _voice_package_hints "${VCPKG_INSTALLED_DIR}/${_voice_triplet}")
    endif()
    list(APPEND _voice_package_hints "${GRIM_PLUGIN_ROOT}/vcpkg_installed/${_voice_triplet}")
endif()
find_package(nlohmann_json CONFIG REQUIRED HINTS ${_voice_package_hints})
find_package(portaudio CONFIG REQUIRED HINTS ${_voice_package_hints})
find_package(Threads REQUIRED)
if(TARGET portaudio)
    set(_voice_portaudio_target portaudio)
elseif(TARGET portaudio_static)
    set(_voice_portaudio_target portaudio_static)
else()
    message(FATAL_ERROR "The PortAudio package must export portaudio or portaudio_static.")
endif()

set(_voice_whisper_build "${GRIM_PLUGIN_ROOT}/external/whisper.cpp/build")
set(_voice_whisper_hints "${GRIM_PLUGIN_ROOT}/deps/lib")
if(APPLE)
    list(APPEND _voice_whisper_hints "${_voice_whisper_build}/src")
endif()
find_library(VOICE_WHISPER_LIBRARY NAMES whisper HINTS ${_voice_whisper_hints} REQUIRED)
get_filename_component(_voice_whisper_lib_dir "${VOICE_WHISPER_LIBRARY}" DIRECTORY)
set(_voice_whisper_include_hints "${_voice_whisper_lib_dir}/../include")
if(_voice_whisper_lib_dir STREQUAL "${_voice_whisper_build}/src")
    list(PREPEND _voice_whisper_include_hints "${_voice_whisper_build}/../include")
endif()
find_path(VOICE_WHISPER_INCLUDE_DIR whisper.h
    HINTS ${_voice_whisper_include_hints} "${GRIM_PLUGIN_ROOT}/deps/include"
    REQUIRED)
add_library(voice_whisper UNKNOWN IMPORTED)
set_target_properties(voice_whisper PROPERTIES
    IMPORTED_LOCATION "${VOICE_WHISPER_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${VOICE_WHISPER_INCLUDE_DIR}")
if(_voice_whisper_lib_dir STREQUAL "${_voice_whisper_build}/src")
    target_include_directories(voice_whisper INTERFACE "${_voice_whisper_build}/../ggml/include")
endif()

# The repo's macOS Whisper build is static and uses the CPU, BLAS and Metal
# backends. Resolve their archives alongside the chosen Whisper build.
if(APPLE AND VOICE_WHISPER_LIBRARY MATCHES "\\.a$")
    set(_voice_ggml_dirs "${_voice_whisper_lib_dir}")
    if(_voice_whisper_lib_dir STREQUAL "${_voice_whisper_build}/src")
        list(APPEND _voice_ggml_dirs
            "${_voice_whisper_build}/ggml/src"
            "${_voice_whisper_build}/ggml/src/ggml-blas"
            "${_voice_whisper_build}/ggml/src/ggml-metal")
    endif()
    foreach(_voice_ggml_library ggml ggml-cpu ggml-blas ggml-metal ggml-base)
        find_file(_voice_ggml_archive NAMES "lib${_voice_ggml_library}.a"
            HINTS ${_voice_ggml_dirs} NO_DEFAULT_PATH NO_CACHE REQUIRED)
        target_link_libraries(voice_whisper INTERFACE "${_voice_ggml_archive}")
        unset(_voice_ggml_archive)
    endforeach()
    target_link_libraries(voice_whisper INTERFACE
        "-framework Accelerate" "-framework Foundation" "-framework Metal" "-framework MetalKit")
endif()
