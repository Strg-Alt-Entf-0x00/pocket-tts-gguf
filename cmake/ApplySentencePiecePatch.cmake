if(NOT DEFINED SENTENCEPIECE_SOURCE_DIR OR NOT DEFINED SENTENCEPIECE_PATCH_FILE)
    message(FATAL_ERROR "SentencePiece patch paths were not provided.")
endif()

file(READ "${SENTENCEPIECE_SOURCE_DIR}/CMakeLists.txt"
    sentencepiece_root_cmake_contents)
file(READ "${SENTENCEPIECE_SOURCE_DIR}/src/CMakeLists.txt"
    sentencepiece_src_cmake_contents)
string(FIND "${sentencepiece_root_cmake_contents}"
    "set(ABSL_ENABLE_INSTALL OFF CACHE BOOL"
    sentencepiece_root_patch_marker)
string(FIND "${sentencepiece_src_cmake_contents}" "if (SPM_IS_TOP_LEVEL)"
    sentencepiece_src_patch_marker)

if(NOT sentencepiece_root_patch_marker EQUAL -1
        AND NOT sentencepiece_src_patch_marker EQUAL -1)
    return()
endif()
if(NOT sentencepiece_root_patch_marker EQUAL -1
        OR NOT sentencepiece_src_patch_marker EQUAL -1)
    message(FATAL_ERROR "SentencePiece source is only partially patched.")
endif()

execute_process(
    COMMAND git apply --whitespace=nowarn "${SENTENCEPIECE_PATCH_FILE}"
    WORKING_DIRECTORY "${SENTENCEPIECE_SOURCE_DIR}"
    RESULT_VARIABLE patch_result
)
if(NOT patch_result EQUAL 0)
    message(FATAL_ERROR
        "Applying the SentencePiece embedded-build patch failed: ${patch_result}")
endif()
