if(POCKET_TTS_BUILD_TESTS)
    add_subdirectory(unit)

    add_test(
        NAME pocket-tts-installed-package-test
        COMMAND "${CMAKE_COMMAND}"
            "-DPROJECT_BUILD_DIR=${PROJECT_BINARY_DIR}"
            "-DPROJECT_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DPACKAGE_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/package-consumer"
            "-DCONFIGURATION=$<CONFIG>"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
            "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
            "-DMULTI_CONFIG=${CMAKE_CONFIGURATION_TYPES}"
            "-DEXECUTABLE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}"
            "-DLICENSE_INSTALL_DIR=${POCKET_TTS_LICENSE_INSTALL_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/package-consumer/validate.cmake"
    )
endif()

if(POCKET_TTS_BUILD_MANUAL_WORKBENCH)
    add_subdirectory(manual)
endif()
