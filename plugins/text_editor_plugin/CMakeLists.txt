cmake_minimum_required(VERSION 3.22)
project(text_editor_plugin LANGUAGES CXX)
include("${CMAKE_CURRENT_LIST_DIR}/../plugin_build.cmake")
find_package(nlohmann_json CONFIG REQUIRED
    HINTS "${GRIM_PLUGIN_ROOT}/vcpkg_installed/x64-windows/share/nlohmann_json")

add_library(text_editor_plugin SHARED text_editor_plugin.cpp)
target_link_libraries(text_editor_plugin PRIVATE nlohmann_json::nlohmann_json)
grim_configure_plugin(text_editor_plugin
    TOOL_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/text_editor_plugin.tools.json")

option(GRIM_TEXT_EDITOR_TESTS "Build Windows text editor provider integration tests" OFF)
if(WIN32 AND GRIM_TEXT_EDITOR_TESTS)
    enable_testing()
    add_executable(text_editor_plugin_tests
        "${GRIM_PLUGIN_ROOT}/tests/text_editor_plugin_tests.cpp"
        "${GRIM_PLUGIN_ROOT}/ui/world_lab/world_document.cpp"
        "${GRIM_PLUGIN_ROOT}/core/plugin_manager.cpp"
        "${GRIM_PLUGIN_ROOT}/core/plugin_api_impl.cpp"
        "${GRIM_PLUGIN_ROOT}/MMO/Core/Registries/ProviderRegistry.cpp"
        "${GRIM_PLUGIN_ROOT}/MMO/Core/Registries/ResourceRegistry.cpp"
        "${GRIM_PLUGIN_ROOT}/MMO/Core/Registries/ToolRegistry.cpp"
        "${GRIM_PLUGIN_ROOT}/MMO/Core/ToolResultJson.cpp")
    target_compile_features(text_editor_plugin_tests PRIVATE cxx_std_20)
    target_compile_definitions(text_editor_plugin_tests PRIVATE GRIM_BUILD_HOST NOMINMAX WIN32_LEAN_AND_MEAN)
    target_include_directories(text_editor_plugin_tests PRIVATE
        "${GRIM_PLUGIN_ROOT}" "${GRIM_PLUGIN_ROOT}/helpers" "${GRIM_PLUGIN_ROOT}/commands")
    target_link_libraries(text_editor_plugin_tests PRIVATE nlohmann_json::nlohmann_json)
    if(MSVC)
        target_compile_options(text_editor_plugin_tests PRIVATE /utf-8)
    endif()
    add_dependencies(text_editor_plugin_tests text_editor_plugin)
    add_test(NAME text_editor_plugin_tests COMMAND text_editor_plugin_tests $<TARGET_FILE:text_editor_plugin>)
endif()
