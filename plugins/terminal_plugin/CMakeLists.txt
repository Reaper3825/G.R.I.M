cmake_minimum_required(VERSION 3.22)
project(grim_terminal_plugin LANGUAGES C CXX)
if(NOT WIN32)
    return()
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../plugin_build.cmake")
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# Pinned upstream sources. Build the terminal engine, without its CLI or optional
# graphics renderer, using the same compiler and CRT as the plugin.
FetchContent_Declare(coffer
    URL https://codeload.github.com/chestso/coffer/tar.gz/ce58c6550916dd89b82024b36969a8559d41d492
    URL_HASH SHA256=92a817f4752f4dfff289606364c1764be5d88d96b71e551343e387b65f81d8f2)
FetchContent_MakeAvailable(coffer)
file(DOWNLOAD
    https://raw.githubusercontent.com/nothings/stb/2c980bb59875b0d32144a71867fbdebb2f77cd20/stb_image.h
    "${CMAKE_CURRENT_BINARY_DIR}/stb_image.h"
    EXPECTED_HASH SHA256=594c2fe35d49488b4382dbfaec8f98366defca819d916ac95becf3e75f4200b3
    TLS_VERIFY ON)
set(coffer_sources
    term parser csi width print reflow keys grapheme scrollback style grid damage
    lines modes palette osc dcs sixel lottie image_store image_decode base64
    osc_1337 apc graphics esc hyperlink log selection introspect)
list(TRANSFORM coffer_sources PREPEND "${coffer_SOURCE_DIR}/src/")
list(TRANSFORM coffer_sources APPEND ".c")
add_library(grim_coffer STATIC ${coffer_sources})
target_compile_features(grim_coffer PRIVATE c_std_11)
target_include_directories(grim_coffer PUBLIC "${coffer_SOURCE_DIR}/include"
    PRIVATE "${coffer_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}")
if(MSVC)
    target_compile_options(grim_coffer PRIVATE /utf-8 /FI"${CMAKE_CURRENT_SOURCE_DIR}/coffer_compat.h")
    target_compile_definitions(grim_coffer PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

find_package(nlohmann_json CONFIG REQUIRED
    HINTS "${GRIM_PLUGIN_ROOT}/vcpkg_installed/x64-windows/share/nlohmann_json")
add_library(terminal_plugin SHARED terminal_plugin.cpp terminal_process.cpp)
grim_configure_plugin(terminal_plugin TOOL_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/terminal_plugin.tools.json")
target_compile_features(terminal_plugin PRIVATE cxx_std_20)
target_link_libraries(terminal_plugin PRIVATE grim_coffer nlohmann_json::nlohmann_json)
