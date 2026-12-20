if(NOT DEFINED PROJECT_BUILD_DIR OR
   NOT DEFINED PROJECT_SOURCE_DIR OR
   NOT DEFINED PACKAGE_TEST_DIR OR
   NOT DEFINED CONFIGURATION OR
   NOT DEFINED LICENSE_INSTALL_DIR)
    message(FATAL_ERROR "Installed-package test arguments are incomplete.")
endif()

set(install_directory "${PACKAGE_TEST_DIR}/install")
set(consumer_build_directory "${PACKAGE_TEST_DIR}/consumer-build")

file(REMOVE_RECURSE "${install_directory}")

execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BUILD_DIR}"
        --prefix "${install_directory}" --config "${CONFIGURATION}"
    RESULT_VARIABLE install_result
)
if(NOT install_result EQUAL 0)
    message(FATAL_ERROR "Installing the package failed: ${install_result}")
endif()

set(required_license_files
    LICENSE
    THIRD_PARTY_NOTICES.md
    ggml-LICENSE
    yyjson-LICENSE
    sentencepiece-LICENSE
    absl-LICENSE
    protobuf-LICENSE
    utf8-range-LICENSE
    darts-clone-LICENSE
    libsais-LICENSE
)
foreach(license_file IN LISTS required_license_files)
    if(NOT EXISTS "${install_directory}/${LICENSE_INSTALL_DIR}/${license_file}")
        message(FATAL_ERROR
            "The installed package is missing license file: ${license_file}")
    endif()
endforeach()

set(configure_command
    "${CMAKE_COMMAND}"
    -S "${PROJECT_SOURCE_DIR}/tests/package-consumer"
    -B "${consumer_build_directory}"
    "-DCMAKE_PREFIX_PATH=${install_directory}"
    "-DCMAKE_BUILD_TYPE=${CONFIGURATION}"
)
if(DEFINED GENERATOR AND NOT GENERATOR STREQUAL "")
    list(APPEND configure_command -G "${GENERATOR}")
endif()
if(DEFINED GENERATOR_PLATFORM AND NOT GENERATOR_PLATFORM STREQUAL "")
    list(APPEND configure_command -A "${GENERATOR_PLATFORM}")
endif()
if(DEFINED GENERATOR_TOOLSET AND NOT GENERATOR_TOOLSET STREQUAL "")
    list(APPEND configure_command -T "${GENERATOR_TOOLSET}")
endif()

execute_process(
    COMMAND ${configure_command}
    RESULT_VARIABLE configure_result
)
if(NOT configure_result EQUAL 0)
    message(FATAL_ERROR
        "Configuring an external package consumer failed: ${configure_result}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${consumer_build_directory}"
        --config "${CONFIGURATION}"
    RESULT_VARIABLE build_result
)
if(NOT build_result EQUAL 0)
    message(FATAL_ERROR
        "Building an external package consumer failed: ${build_result}")
endif()

if(MULTI_CONFIG)
    set(consumer_executable
        "${consumer_build_directory}/${CONFIGURATION}/pocket-tts-package-consumer${EXECUTABLE_SUFFIX}")
else()
    set(consumer_executable
        "${consumer_build_directory}/pocket-tts-package-consumer${EXECUTABLE_SUFFIX}")
endif()

if(WIN32)
    set(ENV{PATH} "${install_directory}/bin;$ENV{PATH}")
else()
    set(ENV{PATH} "${install_directory}/bin:$ENV{PATH}")
endif()
execute_process(
    COMMAND "${consumer_executable}"
    RESULT_VARIABLE run_result
)
if(NOT run_result EQUAL 0)
    message(FATAL_ERROR
        "Running an external package consumer failed: ${run_result}")
endif()
