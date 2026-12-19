add_executable(pocket-tts-converter-test converter_test.cpp)
target_link_libraries(pocket-tts-converter-test PRIVATE pocket-tts::converter ggml::ggml)
add_test(NAME pocket-tts-converter-test COMMAND pocket-tts-converter-test)

add_executable(pocket-tts-engine-api-test engine_api_test.cpp)
target_link_libraries(pocket-tts-engine-api-test PRIVATE pocket-tts::core)
if(POCKET_TTS_USE_OPENMP)
    target_compile_definitions(
        pocket-tts-engine-api-test PRIVATE POCKET_TTS_TEST_WITH_OPENMP)
endif()
if(POCKET_TTS_GGML_CUDA)
    target_compile_definitions(
        pocket-tts-engine-api-test PRIVATE POCKET_TTS_GGML_CUDA)
endif()
add_test(NAME pocket-tts-engine-api-test COMMAND pocket-tts-engine-api-test)

add_executable(pocket-tts-wav-writer-test wav_writer_test.cpp)
target_compile_features(pocket-tts-wav-writer-test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(pocket-tts-wav-writer-test PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(pocket-tts-wav-writer-test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME pocket-tts-wav-writer-test COMMAND pocket-tts-wav-writer-test)

add_executable(pocket-tts-core-parity-test core_parity_and_streaming_test.cpp)
target_link_libraries(pocket-tts-core-parity-test
    PRIVATE
        pocket-tts::core
        pocket-tts::converter
        ggml::ggml
        yyjson::yyjson
)
target_compile_features(pocket-tts-core-parity-test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(pocket-tts-core-parity-test PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(pocket-tts-core-parity-test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME pocket-tts-core-parity-test COMMAND pocket-tts-core-parity-test)

add_executable(pocket-tts-c-api-test c_api_test.c)
target_link_libraries(pocket-tts-c-api-test PRIVATE pocket-tts::core)
set_target_properties(pocket-tts-c-api-test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
if(MSVC)
    target_compile_options(pocket-tts-c-api-test PRIVATE /W4 /utf-8)
else()
    target_compile_options(pocket-tts-c-api-test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME pocket-tts-c-api-test COMMAND pocket-tts-c-api-test)

add_executable(pocket-tts-hardening-test hardening_test.cpp)
target_link_libraries(pocket-tts-hardening-test
    PRIVATE
        pocket-tts::core
        pocket-tts::converter
        ggml::ggml
        yyjson::yyjson
)
target_compile_features(pocket-tts-hardening-test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(pocket-tts-hardening-test PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(pocket-tts-hardening-test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME pocket-tts-hardening-test COMMAND pocket-tts-hardening-test)

set(POCKET_TTS_TEST_SAFETENSORS "" CACHE FILEPATH
    "Optional original checkpoint for real-model native inference tests")
set(POCKET_TTS_TEST_TOKENIZER "" CACHE FILEPATH
    "Optional tokenizer file for real-model native inference tests")
set(POCKET_TTS_TEST_VOICE "" CACHE FILEPATH
    "Optional preset voice file for real-model native inference tests")

set(_pocket_tts_test_asset_count 0)
foreach(_asset_variable IN ITEMS
        POCKET_TTS_TEST_SAFETENSORS
        POCKET_TTS_TEST_TOKENIZER
        POCKET_TTS_TEST_VOICE)
    if(NOT "${${_asset_variable}}" STREQUAL "")
        math(EXPR _pocket_tts_test_asset_count "${_pocket_tts_test_asset_count} + 1")
    endif()
endforeach()

if(_pocket_tts_test_asset_count GREATER 0 AND
   NOT _pocket_tts_test_asset_count EQUAL 3)
    message(FATAL_ERROR
        "Set POCKET_TTS_TEST_SAFETENSORS, POCKET_TTS_TEST_TOKENIZER, and "
        "POCKET_TTS_TEST_VOICE together, or leave all three empty.")
endif()

if(_pocket_tts_test_asset_count EQUAL 3)
    foreach(_asset_variable IN ITEMS
            POCKET_TTS_TEST_SAFETENSORS
            POCKET_TTS_TEST_TOKENIZER
            POCKET_TTS_TEST_VOICE)
        if(NOT EXISTS "${${_asset_variable}}")
            message(FATAL_ERROR
                "${_asset_variable} does not exist: ${${_asset_variable}}")
        endif()
    endforeach()

    set(POCKET_TTS_LOCAL_MODEL
        "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-native-test-model.gguf")
    add_custom_command(
        OUTPUT "${POCKET_TTS_LOCAL_MODEL}"
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${POCKET_TTS_LOCAL_MODEL}"
        COMMAND $<TARGET_FILE:pocket-tts-convert>
            "${POCKET_TTS_TEST_SAFETENSORS}"
            "${POCKET_TTS_LOCAL_MODEL}"
        DEPENDS pocket-tts-convert "${POCKET_TTS_TEST_SAFETENSORS}"
        COMMENT "Converting the original Pocket TTS checkpoint for native inference tests"
        VERBATIM
    )
    add_custom_target(
        pocket-tts-native-test-model
        DEPENDS "${POCKET_TTS_LOCAL_MODEL}"
    )
    add_executable(pocket-tts-native-inference-test native_inference_test.cpp)
    add_dependencies(
        pocket-tts-native-inference-test
        pocket-tts-native-test-model
    )
    target_link_libraries(pocket-tts-native-inference-test PRIVATE pocket-tts::core)
    if(POCKET_TTS_USE_OPENMP)
        target_compile_definitions(
            pocket-tts-native-inference-test PRIVATE POCKET_TTS_TEST_WITH_OPENMP)
    endif()
    if(POCKET_TTS_GGML_CUDA)
        target_compile_definitions(
            pocket-tts-native-inference-test PRIVATE POCKET_TTS_GGML_CUDA)
    endif()
    add_test(
        NAME pocket-tts-native-inference-test
        COMMAND pocket-tts-native-inference-test
            "${POCKET_TTS_LOCAL_MODEL}"
            "${POCKET_TTS_TEST_TOKENIZER}"
            "${POCKET_TTS_TEST_VOICE}"
            cpu
            "${CMAKE_CURRENT_BINARY_DIR}/cloned-voice-cpu.safetensors"
    )
    set_tests_properties(pocket-tts-native-inference-test PROPERTIES TIMEOUT 300)
    if(POCKET_TTS_GGML_CUDA)
        add_test(
            NAME pocket-tts-native-inference-cuda-test
            COMMAND pocket-tts-native-inference-test
                "${POCKET_TTS_LOCAL_MODEL}"
                "${POCKET_TTS_TEST_TOKENIZER}"
                "${POCKET_TTS_TEST_VOICE}"
                cuda
                "${CMAKE_CURRENT_BINARY_DIR}/cloned-voice-cuda.safetensors"
        )
        set_tests_properties(
            pocket-tts-native-inference-cuda-test
            PROPERTIES
                TIMEOUT 300
                SKIP_RETURN_CODE 77
                ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0"
        )
    endif()
else()
    message(STATUS
        "Real-model native inference test disabled; set the three "
        "POCKET_TTS_TEST_* file paths to enable it.")
endif()
