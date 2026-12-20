cmake_minimum_required(VERSION 3.21)
project(pocket_tts_gguf VERSION 0.1.0 LANGUAGES C CXX)
if(POLICY CMP0194)
    cmake_policy(SET CMP0194 OLD)
    # ggml 1.3.0 enables ASM with MSVC even though cl is not an assembler.
    set(CMAKE_POLICY_DEFAULT_CMP0194 OLD)
endif()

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
    if(NOT TARGET ggml)
        FetchContent_Declare(
            ggml
            GIT_REPOSITORY https://github.com/ggml-org/ggml.git
            GIT_TAG 1b7fc2e968acd728a254926a97e673ce375e0942
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(ggml)
    elseif(DEFINED ggml_v1_3_0_SOURCE_DIR)
        set(ggml_SOURCE_DIR "${ggml_v1_3_0_SOURCE_DIR}")
    endif()

    FetchContent_Declare(
        yyjson
        GIT_REPOSITORY https://github.com/ibireme/yyjson.git
        GIT_TAG 0.13.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(yyjson)

    set(sentencepiece_fetch_options)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        set(sentencepiece_fetch_options EXCLUDE_FROM_ALL)
    endif()
    FetchContent_Declare(
        sentencepiece
        ${sentencepiece_fetch_options}
        GIT_REPOSITORY https://github.com/google/sentencepiece.git
        GIT_TAG v0.2.3
        GIT_SHALLOW TRUE
        PATCH_COMMAND "${CMAKE_COMMAND}"
            "-DSENTENCEPIECE_SOURCE_DIR=<SOURCE_DIR>"
            "-DSENTENCEPIECE_PATCH_FILE=${CMAKE_CURRENT_LIST_DIR}/cmake/patches/sentencepiece-v0.2.3-embedded-install.patch"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/ApplySentencePiecePatch.cmake"
    )
    set(SPM_ENABLE_SHARED ON CACHE BOOL "" FORCE)
    set(SPM_ENABLE_LITE OFF CACHE BOOL "" FORCE)
    set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(sentencepiece)
    FetchContent_GetProperties(abseil-cpp SOURCE_DIR POCKET_TTS_ABSEIL_SOURCE_DIR)
    FetchContent_GetProperties(protobuf SOURCE_DIR POCKET_TTS_PROTOBUF_SOURCE_DIR)
else()
    find_package(ggml 1.3.0 CONFIG REQUIRED)
    find_package(yyjson CONFIG REQUIRED)
    find_package(sentencepiece CONFIG REQUIRED)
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

if(NOT TARGET sentencepiece::sentencepiece)
    message(FATAL_ERROR
        "The sentencepiece::sentencepiece target is required. Enable "
        "POCKET_TTS_FETCH_DEPENDENCIES or provide that target from a parent project.")
endif()
if(NOT TARGET absl::status)
    find_package(absl CONFIG REQUIRED)
endif()

if(NOT TARGET yyjson::yyjson)
    add_library(yyjson::yyjson ALIAS yyjson)
endif()

add_library(pocket-tts-sentencepiece-runtime SHARED
    src/pocket_tts/sentencepiece_runtime.cpp
)
add_library(pocket-tts::sentencepiece-runtime ALIAS
    pocket-tts-sentencepiece-runtime)
set_target_properties(pocket-tts-sentencepiece-runtime PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(pocket-tts-sentencepiece-runtime
    PRIVATE sentencepiece::sentencepiece absl::status)
target_compile_features(pocket-tts-sentencepiece-runtime PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(pocket-tts-sentencepiece-runtime
        PRIVATE /W4 /permissive- /utf-8)
    target_compile_definitions(pocket-tts-sentencepiece-runtime
        PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(pocket-tts-sentencepiece-runtime
        PRIVATE -Wall -Wextra -Wpedantic)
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
)
target_link_libraries(pocket-tts-core
    PRIVATE
        pocket-tts-ggml-dependency
        "$<BUILD_INTERFACE:pocket-tts::sentencepiece-runtime>"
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
    EXPORT pocket-tts-gguf-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(TARGETS pocket-tts-sentencepiece-runtime
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
if(POCKET_TTS_FETCH_DEPENDENCIES)
    set_target_properties(sentencepiece PROPERTIES INSTALL_RPATH "")
    install(TARGETS sentencepiece
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    if(WIN32)
        foreach(runtime_target IN ITEMS
                abseil_dll libprotobuf-lite utf8_validity)
            if(TARGET ${runtime_target})
                get_target_property(runtime_target_type
                    ${runtime_target} TYPE)
                if(runtime_target_type STREQUAL "SHARED_LIBRARY")
                    install(FILES "$<TARGET_FILE:${runtime_target}>"
                        DESTINATION "${CMAKE_INSTALL_BINDIR}")
                endif()
            endif()
        endforeach()
    endif()
endif()
set(POCKET_TTS_SENTENCEPIECE_TARGETS_FILE
    "${CMAKE_CURRENT_BINARY_DIR}/pocket-tts-gguf-sentencepiece-runtime-target.cmake")
string(CONCAT POCKET_TTS_SENTENCEPIECE_TARGETS_CONTENT
"if(NOT TARGET pocket-tts::sentencepiece-runtime)\n"
"    add_library(pocket-tts::sentencepiece-runtime SHARED IMPORTED)\n"
"    if(WIN32)\n"
"        set_target_properties(pocket-tts::sentencepiece-runtime PROPERTIES\n"
"            IMPORTED_LOCATION \"\${PACKAGE_PREFIX_DIR}/${CMAKE_INSTALL_BINDIR}/$<TARGET_FILE_NAME:pocket-tts-sentencepiece-runtime>\"\n"
"            IMPORTED_IMPLIB \"\${PACKAGE_PREFIX_DIR}/${CMAKE_INSTALL_LIBDIR}/$<TARGET_LINKER_FILE_NAME:pocket-tts-sentencepiece-runtime>\")\n"
"    else()\n"
"        set_target_properties(pocket-tts::sentencepiece-runtime PROPERTIES\n"
"            IMPORTED_LOCATION \"\${PACKAGE_PREFIX_DIR}/${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:pocket-tts-sentencepiece-runtime>\")\n"
"    endif()\n"
"endif()\n"
)
file(GENERATE
    OUTPUT "${POCKET_TTS_SENTENCEPIECE_TARGETS_FILE}"
    CONTENT "${POCKET_TTS_SENTENCEPIECE_TARGETS_CONTENT}"
)
install(FILES "${POCKET_TTS_SENTENCEPIECE_TARGETS_FILE}"
    DESTINATION "${POCKET_TTS_CMAKE_INSTALL_DIR}")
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
        "${POCKET_TTS_ABSEIL_SOURCE_DIR}/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME absl-LICENSE)
    install(FILES
        "${POCKET_TTS_PROTOBUF_SOURCE_DIR}/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME protobuf-LICENSE)
    install(FILES
        "${POCKET_TTS_PROTOBUF_SOURCE_DIR}/third_party/utf8_range/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME utf8-range-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/darts_clone/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME darts-clone-LICENSE)
    install(FILES
        "${sentencepiece_SOURCE_DIR}/third_party/libsais/LICENSE"
        DESTINATION "${POCKET_TTS_LICENSE_INSTALL_DIR}"
        RENAME libsais-LICENSE)
endif()
