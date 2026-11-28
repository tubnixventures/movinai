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

# Core infrastructure library (Milestone 1)
add_library(movin_core STATIC
    core/json.cpp
    core/platform.cpp
    core/logger.cpp
    core/config.cpp
)
target_include_directories(movin_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_core PUBLIC Threads::Threads movin_warnings)

# Memory, Scalar Math & Tensor Engine (Milestone 2)
add_library(movin_memory STATIC
    memory/aligned_allocator.cpp
)
target_include_directories(movin_memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_memory PUBLIC movin_core movin_warnings)

add_library(movin_math STATIC
    math/scalar_math.cpp
)
target_include_directories(movin_math PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_math PUBLIC movin_core movin_warnings)

add_library(movin_tensor STATIC
    tensor/cpu_tensor.cpp
    tensor/scalar_backend.cpp
)
target_include_directories(movin_tensor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_tensor PUBLIC movin_core movin_memory movin_math movin_warnings)

# Autograd Engine (Milestone 3)
add_library(movin_autograd STATIC
    autograd/scalar_node.cpp
    autograd/variable.cpp
    autograd/ops.cpp
    autograd/grad_check.cpp
)
target_include_directories(movin_autograd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_autograd PUBLIC movin_core movin_tensor movin_warnings)

# Code-aware Byte-level BPE Tokenizer (Milestone 4)
add_library(movin_tokenizer STATIC
    tokenizer/bpe_tokenizer.cpp
)
target_include_directories(movin_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_tokenizer PUBLIC movin_core movin_warnings)

# Causal Attention, GQA, Online Softmax & Prefix KV Cache (Milestone 5)
add_library(movin_attention STATIC
    attention/kv_cache.cpp
    attention/causal_attention.cpp
)
target_include_directories(movin_attention PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_attention PUBLIC movin_core movin_autograd movin_warnings)

# Autoregressive Decoder-Only Transformer (Milestone 5)
add_library(movin_neural STATIC
    neural/transformer_block.cpp
    neural/transformer_model.cpp
)
target_include_directories(movin_neural PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_neural PUBLIC movin_core movin_autograd movin_attention movin_warnings)

# Optimizer, Gradient Clipping & LR Scheduling (Milestone 6)
add_library(movin_optimizer STATIC
    optimizer/lr_scheduler.cpp
    optimizer/adamw.cpp
)
target_include_directories(movin_optimizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_optimizer PUBLIC movin_core movin_autograd movin_warnings)

# Dataset Packing, Storage Checkpoints & Training Pipeline (Milestones 7-8)
add_library(movin_datasets STATIC
    datasets/token_shard.cpp
    datasets/dataset_packer.cpp
    datasets/corpus_builder.cpp
)
target_include_directories(movin_datasets PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_datasets PUBLIC movin_core movin_tensor movin_tokenizer movin_warnings)

add_library(movin_storage STATIC
    storage/checkpoint.cpp
)
target_include_directories(movin_storage PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_storage PUBLIC movin_core movin_neural movin_optimizer movin_datasets movin_warnings)

add_library(movin_training STATIC
    training/trainer.cpp
)
target_include_directories(movin_training PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_training PUBLIC movin_core movin_neural movin_optimizer movin_datasets movin_storage movin_warnings)

# Empirical Evaluation Library (Milestone 8)
add_library(movin_evaluation STATIC
    evaluation/evaluator.cpp
)
target_include_directories(movin_evaluation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_evaluation PUBLIC movin_core movin_neural movin_tokenizer movin_datasets movin_math movin_warnings)

# CPU-only agentic harness & constrained decoding libraries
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

# CPU Inference Engine, Sampler & Interactive Chat Session (Milestone 9)
add_library(movin_inference STATIC
    inference/sampler.cpp
    inference/inference_engine.cpp
)
target_include_directories(movin_inference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(movin_inference PUBLIC
    movin_core movin_neural movin_tokenizer movin_storage movin_grammar movin_agent_memory movin_warnings
)

# Header-only interface targets for upcoming neural/training modules
add_library(movin_interfaces INTERFACE)
target_include_directories(movin_interfaces INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# Application entry points
add_executable(movin_cli api/movin_cli.cpp)
target_link_libraries(movin_cli PRIVATE
    movin_core movin_training movin_inference movin_security movin_tools movin_agent_memory
    movin_interfaces movin_warnings
)

add_executable(movin_train training/train_main.cpp)
target_link_libraries(movin_train PRIVATE movin_core movin_training movin_interfaces movin_warnings)

add_executable(movin_baseline training/baseline_runner.cpp)
target_link_libraries(movin_baseline PRIVATE
    movin_core movin_training movin_evaluation movin_datasets movin_tokenizer movin_interfaces movin_warnings
)

add_executable(movin_chat inference/chat_main.cpp)
target_link_libraries(movin_chat PRIVATE movin_core movin_inference movin_interfaces movin_warnings)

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

    add_executable(test_memory_and_math tests/test_memory_and_math.cpp)
    target_link_libraries(test_memory_and_math PRIVATE movin_core movin_memory movin_math movin_warnings)
    add_test(NAME movin.memory_and_math COMMAND test_memory_and_math)

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE movin_core movin_tensor movin_warnings)
    add_test(NAME movin.tensor COMMAND test_tensor)

    add_executable(test_autograd tests/test_autograd.cpp)
    target_link_libraries(test_autograd PRIVATE movin_core movin_autograd movin_warnings)
    add_test(NAME movin.autograd COMMAND test_autograd)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE movin_core movin_tokenizer movin_warnings)
    add_test(NAME movin.tokenizer COMMAND test_tokenizer)

    add_executable(test_transformer tests/test_transformer.cpp)
    target_compile_definitions(test_transformer PRIVATE
        MOVIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_transformer PRIVATE movin_core movin_neural movin_warnings)
    add_test(NAME movin.transformer COMMAND test_transformer)

    add_executable(test_optimizer tests/test_optimizer.cpp)
    target_link_libraries(test_optimizer PRIVATE movin_core movin_neural movin_optimizer movin_warnings)
    add_test(NAME movin.optimizer COMMAND test_optimizer)

    add_executable(test_training_pipeline tests/test_training_pipeline.cpp)
    target_link_libraries(test_training_pipeline PRIVATE movin_core movin_training movin_warnings)
    add_test(NAME movin.training_pipeline COMMAND test_training_pipeline)

    add_executable(test_baseline_eval tests/test_baseline_eval.cpp)
    target_compile_definitions(test_baseline_eval PRIVATE
        MOVIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_baseline_eval PRIVATE
        movin_core movin_training movin_evaluation movin_datasets movin_tokenizer movin_warnings
    )
    add_test(NAME movin.baseline_eval COMMAND test_baseline_eval)

    add_executable(test_inference tests/test_inference.cpp)
    target_link_libraries(test_inference PRIVATE
        movin_core movin_inference movin_optimizer movin_warnings
    )
    add_test(NAME movin.inference COMMAND test_inference)
endif()
