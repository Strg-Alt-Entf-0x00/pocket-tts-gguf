cmake_minimum_required(VERSION 3.21)
project(pocket_tts_package_consumer LANGUAGES CXX)

find_package(pocket-tts-gguf CONFIG REQUIRED)

add_executable(pocket-tts-package-consumer main.cpp)
target_link_libraries(pocket-tts-package-consumer
    PRIVATE pocket-tts::core pocket-tts::converter
)
