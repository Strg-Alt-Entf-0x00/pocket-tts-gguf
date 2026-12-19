find_package(Qt6 6.5 REQUIRED COMPONENTS Widgets Multimedia)

add_executable(pocket-tts-manual-workbench workbench.cpp)
add_dependencies(pocket-tts-manual-workbench pocket-tts-generate)
target_link_libraries(
    pocket-tts-manual-workbench
    PRIVATE Qt6::Widgets Qt6::Multimedia
)
target_compile_features(pocket-tts-manual-workbench PRIVATE cxx_std_20)

if(POCKET_TTS_GGML_CUDA)
    target_compile_definitions(
        pocket-tts-manual-workbench PRIVATE POCKET_TTS_MANUAL_HAS_CUDA)
endif()
if(POCKET_TTS_GGML_METAL)
    target_compile_definitions(
        pocket-tts-manual-workbench PRIVATE POCKET_TTS_MANUAL_HAS_METAL)
endif()
if(POCKET_TTS_GGML_VULKAN)
    target_compile_definitions(
        pocket-tts-manual-workbench PRIVATE POCKET_TTS_MANUAL_HAS_VULKAN)
endif()

if(MSVC)
    target_compile_options(
        pocket-tts-manual-workbench PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(
        pocket-tts-manual-workbench PRIVATE -Wall -Wextra -Wpedantic)
endif()
