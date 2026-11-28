cmake_minimum_required(VERSION 3.20)

project(movin_ai
    VERSION 0.1.0
    DESCRIPTION "MOVIN AI: CPU-native C++20 neural language model"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MOVIN_BUILD_TESTS "Build MOVIN AI unit test suite" ON)
option(MOVIN_ENABLE_SANITIZERS "Enable Address/UndefinedBehavior sanitizers on GCC/Clang" OFF)
option(MOVIN_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

find_package(Threads REQUIRED)

add_library(movin_warnings INTERFACE)
if(MSVC)
    target_compile_options(movin_warnings INTERFACE /W4 /permissive-)
    if(MOVIN_WARNINGS_AS_ERRORS)
        target_compile_options(movin_warnings INTERFACE /WX)
    endif()
else()
    target_compile_options(movin_warnings INTERFACE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        -Wshadow
    )
    if(MOVIN_WARNINGS_AS_ERRORS)
        target_compile_options(movin_warnings INTERFACE -Werror)
    endif()
    if(MOVIN_ENABLE_SANITIZERS)
        target_compile_options(movin_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(movin_warnings INTERFACE -fsanitize=address,undefined)
    endif()
endif()

# Core infrastructure library
add_library(movin_core STATIC
    core/json.cpp
    core/platform.cpp
    core/logger.cpp
    core/config.cpp
)
target_include_directories(movin_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_core PUBLIC Threads::Threads movin_warnings)

# CPU-only Claude-Code-grade harness & constrained decoding libraries
add_library(movin_grammar STATIC
    inference/grammar_fsm.cpp
)
target_include_directories(movin_grammar PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_grammar PUBLIC movin_warnings)

add_library(movin_security STATIC
    security/permissions.cpp
)
target_include_directories(movin_security PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_security PUBLIC movin_core movin_warnings)

add_library(movin_tools STATIC
    tools/code_search.cpp
)
target_include_directories(movin_tools PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_tools PUBLIC movin_core movin_security movin_warnings)

add_library(movin_agent_memory STATIC
    agent/project_memory.cpp
)
target_include_directories(movin_agent_memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_agent_memory PUBLIC movin_core movin_warnings)

# Header-only interface targets for upcoming neural/tensor/training modules
add_library(movin_interfaces INTERFACE)
target_include_directories(movin_interfaces INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# Application entry points
add_executable(movin_cli api/movin_cli.cpp)
target_link_libraries(movin_cli PRIVATE
    movin_core movin_grammar movin_security movin_tools movin_agent_memory
    movin_interfaces movin_warnings
)

add_executable(movin_train training/train_main.cpp)
target_link_libraries(movin_train PRIVATE movin_core movin_interfaces movin_warnings)

add_executable(movin_chat inference/chat_main.cpp)
target_link_libraries(movin_chat PRIVATE movin_core movin_grammar movin_interfaces movin_warnings)

add_executable(movin_config_inspector examples/config_inspector.cpp)
target_link_libraries(movin_config_inspector PRIVATE movin_core movin_interfaces movin_warnings)

if(MOVIN_BUILD_TESTS)
    enable_testing()

    add_executable(test_config_and_resources tests/test_config_and_resources.cpp)
    target_compile_definitions(test_config_and_resources PRIVATE
        MOVIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_config_and_resources PRIVATE movin_core movin_interfaces movin_warnings)
    add_test(NAME movin.config_and_resources COMMAND test_config_and_resources)

    add_executable(test_platform_and_logger tests/test_platform_and_logger.cpp)
    target_link_libraries(test_platform_and_logger PRIVATE movin_core movin_interfaces movin_warnings)
    add_test(NAME movin.platform_and_logger COMMAND test_platform_and_logger)

    add_executable(test_interfaces tests/test_interfaces.cpp)
    target_link_libraries(test_interfaces PRIVATE movin_core movin_grammar movin_interfaces movin_warnings)
    add_test(NAME movin.interfaces COMMAND test_interfaces)

    add_executable(test_agentic_systems tests/test_agentic_systems.cpp)
    target_link_libraries(test_agentic_systems PRIVATE
        movin_core movin_grammar movin_security movin_tools movin_agent_memory movin_warnings
    )
    add_test(NAME movin.agentic_systems COMMAND test_agentic_systems)
endif()
