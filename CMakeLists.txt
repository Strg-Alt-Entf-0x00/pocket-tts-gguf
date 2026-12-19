cmake_minimum_required(VERSION 3.21)
project(pocket_tts_gguf VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(POCKET_TTS_LICENSE_INSTALL_DIR
    "${CMAKE_INSTALL_DATADIR}/licenses/pocket-tts-gguf")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${PROJECT_SOURCE_DIR}/.dist/Release" CACHE PATH
        "Project-local install staging directory" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

add_compile_definitions(GGML_MAX_NAME=128)

option(POCKET_TTS_BUILD_TESTS "Build focused project tests" ON)
option(POCKET_TTS_BUILD_MANUAL_WORKBENCH
    "Build the optional Qt-based manual engine workbench" OFF)
option(POCKET_TTS_FETCH_DEPENDENCIES
    "Fetch pinned GGML, yyjson, and SentencePiece dependencies" ON)
option(POCKET_TTS_GGML_HOST_OPTIMIZATION
    "Optimize GGML for the build host instead of a portable CPU baseline" ON)
option(POCKET_TTS_GGML_CUDA
    "Enable CUDA for GGML transformer matrix projections (Flow LM and Mimi)" OFF)
option(POCKET_TTS_GGML_METAL
    "Enable Metal GPU acceleration for Apple Silicon / macOS" OFF)
option(POCKET_TTS_GGML_VULKAN
    "Enable Vulkan GPU acceleration for cross-vendor GPUs" OFF)
option(POCKET_TTS_BUILD_SHARED
    "Build pocket-tts-core as a shared library (DLL/.so/.dylib) for C ABI / FFI" OFF)

if(POCKET_TTS_BUILD_SHARED)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(POCKET_TTS_FETCH_DEPENDENCIES)
    include(FetchContent)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE ${POCKET_TTS_GGML_HOST_OPTIMIZATION} CACHE BOOL "" FORCE)
    if(POCKET_TTS_GGML_CUDA)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
    endif()
    if(POCKET_TTS_GGML_METAL)
        set(GGML_METAL ON CACHE BOOL "" FORCE)
    endif()
    if(POCKET_TTS_GGML_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    endif()
    if(NOT POCKET_TTS_GGML_HOST_OPTIMIZATION)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
            foreach(feature
                    SSE42 AVX AVX_VNNI AVX2 BMI2 FMA F16C
                    AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16
                    AMX_TILE AMX_INT8 AMX_BF16)
                set(GGML_${feature} OFF CACHE BOOL "" FORCE)
            endforeach()
        endif()
    endif()
    FetchContent_Declare(
        ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG 1b7fc2e968acd728a254926a97e673ce375e0942
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(ggml)

    FetchContent_Declare(
        yyjson
        GIT_REPOSITORY https://github.com/ibireme/yyjson.git
        GIT_TAG 0.13.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(yyjson)

    FetchContent_Declare(
        sentencepiece
        GIT_REPOSITORY https://github.com/google/sentencepiece.git
        GIT_TAG v0.2.1
        GIT_SHALLOW TRUE
    )
    set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
    set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(sentencepiece)
else()
    find_package(ggml 1.3.0 CONFIG REQUIRED)
    find_package(yyjson CONFIG REQUIRED)
endif()

if(POCKET_TTS_GGML_CUDA)
    if(NOT TARGET ggml-cuda AND NOT TARGET ggml::ggml-cuda)
        message(FATAL_ERROR
            "POCKET_TTS_GGML_CUDA requires GGML v1.3.0 configured with GGML_CUDA.")
    endif()
endif()
if(POCKET_TTS_GGML_METAL)
    if(NOT TARGET ggml-metal AND NOT TARGET ggml::ggml-metal)
        message(FATAL_ERROR
            "POCKET_TTS_GGML_METAL requires GGML v1.3.0 configured with GGML_METAL.")
    endif()
endif()
if(POCKET_TTS_GGML_VULKAN)
    if(NOT TARGET ggml-vulkan AND NOT TARGET ggml::ggml-vulkan)
        message(FATAL_ERROR
            "POCKET_TTS_GGML_VULKAN requires GGML v1.3.0 configured with GGML_VULKAN.")
    endif()
endif()

find_package(OpenMP QUIET COMPONENTS CXX)
set(POCKET_TTS_USE_OPENMP OFF)
if(OpenMP_CXX_FOUND)
    set(POCKET_TTS_USE_OPENMP ON)
endif()

if(NOT TARGET sentencepiece-static)
    message(FATAL_ERROR
        "The sentencepiece-static target is required. Enable "
        "POCKET_TTS_FETCH_DEPENDENCIES or provide that target from a parent project.")
endif()

if(NOT TARGET yyjson::yyjson)
    add_library(yyjson::yyjson ALIAS yyjson)
endif()

add_library(pocket-tts-ggml-dependency INTERFACE IMPORTED GLOBAL)
set_property(TARGET pocket-tts-ggml-dependency PROPERTY
    INTERFACE_LINK_LIBRARIES ggml::ggml)
add_library(pocket-tts-yyjson-dependency INTERFACE IMPORTED GLOBAL)
set_property(TARGET pocket-tts-yyjson-dependency PROPERTY
    INTERFACE_LINK_LIBRARIES yyjson::yyjson)

if(POCKET_TTS_BUILD_SHARED)
    set(POCKET_TTS_CORE_LIB_TYPE SHARED)
else()
    set(POCKET_TTS_CORE_LIB_TYPE STATIC)
endif()

add_library(pocket-tts-core ${POCKET_TTS_CORE_LIB_TYPE}
    src/pocket_tts/engine.cpp
    src/pocket_tts/engine_audio_ops.cpp
    src/pocket_tts/engine_math_ops.cpp
    src/pocket_tts/engine_tensor_ops.cpp
    src/pocket_tts/engine_text.cpp
    src/pocket_tts/engine_voice_io.cpp
    src/pocket_tts/pocket_tts_c.cpp
)
add_library(pocket-tts::core ALIAS pocket-tts-core)
set_target_properties(pocket-tts-core PROPERTIES EXPORT_NAME core)
set_target_properties(sentencepiece-static PROPERTIES EXPORT_NAME sentencepiece)
add_library(pocket-tts::sentencepiece ALIAS sentencepiece-static)
if(POCKET_TTS_BUILD_SHARED)
    set_target_properties(pocket-tts-core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_compile_definitions(pocket-tts-core
        PUBLIC POCKET_TTS_SHARED
        PRIVATE POCKET_TTS_BUILDING_DLL
    )
endif()
target_include_directories(pocket-tts-core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        $<$<BOOL:${sentencepiece_SOURCE_DIR}>:${sentencepiece_SOURCE_DIR}/src>
)
target_link_libraries(pocket-tts-core
    PRIVATE
        pocket-tts-ggml-dependency
        "$<BUILD_INTERFACE:pocket-tts::sentencepiece>"
        "$<INSTALL_INTERFACE:pocket-tts::sentencepiece>"
        pocket-tts-yyjson-dependency
)
if(POCKET_TTS_USE_OPENMP)
    target_link_libraries(pocket-tts-core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(pocket-tts-core PRIVATE POCKET_TTS_USE_OPENMP)
endif()
if(POCKET_TTS_GGML_CUDA)
    target_compile_definitions(pocket-tts-core PRIVATE POCKET_TTS_GGML_CUDA)
endif()
if(POCKET_TTS_GGML_METAL)
    target_compile_definitions(pocket-tts-core PRIVATE POCKET_TTS_GGML_METAL)
endif()
if(POCKET_TTS_GGML_VULKAN)
    target_compile_definitions(pocket-tts-core PRIVATE POCKET_TTS_GGML_VULKAN)
endif()
target_compile_features(pocket-tts-core PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(pocket-tts-core PRIVATE /W4 /permissive- /utf-8)
    target_compile_definitions(pocket-tts-core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(pocket-tts-core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(pocket-tts-converter STATIC
    src/converter/safetensors_to_gguf.cpp
)
add_library(pocket-tts::converter ALIAS pocket-tts-converter)
set_target_properties(pocket-tts-converter PROPERTIES EXPORT_NAME converter)
target_include_directories(pocket-tts-converter
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(pocket-tts-converter
    PRIVATE
        pocket-tts-ggml-dependency
        pocket-tts-yyjson-dependency
)
target_compile_features(pocket-tts-converter PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(pocket-tts-converter PRIVATE /W4 /permissive- /utf-8)
    target_compile_definitions(pocket-tts-converter PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(pocket-tts-converter PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(pocket-tts-convert tools/pocket_tts_convert.cpp)
target_link_libraries(pocket-tts-convert PRIVATE pocket-tts::converter)

if(POCKET_TTS_BUILD_TESTS OR POCKET_TTS_BUILD_MANUAL_WORKBENCH)
    enable_testing()
    add_subdirectory(tests)
endif()

add_executable(pocket-tts-generate tools/pocket_tts_generate.cpp)
target_link_libraries(pocket-tts-generate PRIVATE pocket-tts::core pocket-tts::converter)

if(APPLE)
    set_target_properties(pocket-tts-convert pocket-tts-generate PROPERTIES
        INSTALL_RPATH "@executable_path/../${CMAKE_INSTALL_LIBDIR}"
    )
elseif(UNIX)
    set_target_properties(pocket-tts-convert pocket-tts-generate PROPERTIES
        INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
    )
endif()

set(POCKET_TTS_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/pocket-tts-gguf")

install(TARGETS
    pocket-tts-core
    pocket-tts-converter
    pocket-tts-convert
    pocket-tts-generate
    sentencepiece-static
    EXPORT pocket-tts-gguf-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT pocket-tts-gguf-targets
    FILE pocket-tts-gguf-targets.cmake
    NAMESPACE pocket-tts::
    DESTINATION "${POCKET_TTS_CMAKE_INSTALL_DIR}"
)

configure_package_config_file(
    cmake/pocket-tts-gguf-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-gguf-config.cmake"
    INSTALL_DESTINATION "${POCKET_TTS_CMAKE_INSTALL_DIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-gguf-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-gguf-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-gguf-config-version.cmake"
    DESTINATION "${POCKET_TTS_CMAKE_INSTALL_DIR}"
)

install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}")
if(POCKET_TTS_FETCH_DEPENDENCIES)
    install(FILES "${ggml_SOURCE_DIR}/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME ggml-LICENSE)
    install(FILES "${yyjson_SOURCE_DIR}/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME yyjson-LICENSE)
    install(FILES "${sentencepiece_SOURCE_DIR}/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME sentencepiece-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/absl/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME absl-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/darts_clone/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME darts-clone-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/esaxx/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME esaxx-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/protobuf-lite/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME protobuf-lite-LICENSE)
endif()
