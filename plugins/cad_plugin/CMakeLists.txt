cmake_minimum_required(VERSION 3.22)
project(cad_plugin LANGUAGES CXX)
include("${CMAKE_CURRENT_LIST_DIR}/../plugin_build.cmake")

find_package(nlohmann_json CONFIG REQUIRED HINTS "${GRIM_PLUGIN_ROOT}/vcpkg_installed/x64-windows/share/nlohmann_json")
add_library(cad_plugin SHARED cad_plugin.cpp ui/cad_panel.cpp)
grim_configure_plugin(cad_plugin
    TOOL_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/cad_plugin.tools.json")
target_compile_features(cad_plugin PRIVATE cxx_std_20)
target_include_directories(cad_plugin PRIVATE
    "${GRIM_PLUGIN_ROOT}/ui"
    "${GRIM_PLUGIN_ROOT}/external/bgfx.cmake/bgfx/include"
    "${GRIM_PLUGIN_ROOT}/external/bgfx.cmake/bx/include")
target_link_libraries(cad_plugin PRIVATE nlohmann_json::nlohmann_json)

# The native panel and rendering interfaces import the host's implementations.
if(TARGET GRIM)
    target_link_libraries(cad_plugin PRIVATE GRIM_EXPORT)
elseif(WIN32)
    set(GRIM_HOST_IMPORT_LIBRARY "" CACHE FILEPATH "Matching GRIM host import library for native UI plugins")
    if(NOT EXISTS "${GRIM_HOST_IMPORT_LIBRARY}")
        message(FATAL_ERROR "cad_plugin requires GRIM_HOST_IMPORT_LIBRARY from a matching host build")
    endif()
    target_link_libraries(cad_plugin PRIVATE "${GRIM_HOST_IMPORT_LIBRARY}")
elseif(APPLE)
    target_link_options(cad_plugin PRIVATE "-undefined" "dynamic_lookup")
endif()
