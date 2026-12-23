if(NOT DEFINED SENTENCEPIECE_SOURCE_DIR)
    message(FATAL_ERROR "SentencePiece source path was not provided.")
endif()

file(READ "${SENTENCEPIECE_SOURCE_DIR}/CMakeLists.txt"
    sentencepiece_root_cmake_contents)
file(READ "${SENTENCEPIECE_SOURCE_DIR}/src/CMakeLists.txt"
    sentencepiece_src_cmake_contents)
string(FIND "${sentencepiece_root_cmake_contents}" "set(ABSL_ENABLE_INSTALL OFF CACHE BOOL"
    sentencepiece_root_patch_marker)
string(FIND "${sentencepiece_src_cmake_contents}"
    "if (SPM_IS_TOP_LEVEL)\n# ==============================================================================\n# 6."
    sentencepiece_src_patch_marker)

if(NOT sentencepiece_root_patch_marker EQUAL -1 AND NOT sentencepiece_src_patch_marker EQUAL -1)
    return()
endif()
if(NOT sentencepiece_root_patch_marker EQUAL -1 OR NOT sentencepiece_src_patch_marker EQUAL -1)
    message(FATAL_ERROR "SentencePiece source is only partially patched.")
endif()

set(sentencepiece_absl_original
    "  set(ABSL_ENABLE_INSTALL ON CACHE BOOL \"Enable abseil install\" FORCE)")
set(sentencepiece_absl_replacement
    "  if(SPM_IS_TOP_LEVEL)\n    set(ABSL_ENABLE_INSTALL ON CACHE BOOL \"Enable abseil install\" FORCE)\n  else()\n    set(ABSL_ENABLE_INSTALL OFF CACHE BOOL \"Enable abseil install\" FORCE)\n  endif()")
string(REPLACE "${sentencepiece_absl_original}" "${sentencepiece_absl_replacement}"
    sentencepiece_root_cmake_contents_updated "${sentencepiece_root_cmake_contents}")
string(FIND "${sentencepiece_root_cmake_contents_updated}" "set(ABSL_ENABLE_INSTALL OFF CACHE BOOL"
    sentencepiece_absl_replace_marker)
if(sentencepiece_absl_replace_marker EQUAL -1)
    message(FATAL_ERROR "SentencePiece Abseil install block was not recognized.")
endif()
set(sentencepiece_root_cmake_contents "${sentencepiece_root_cmake_contents_updated}")

set(sentencepiece_install_section_marker "# ==============================================================================\n# 6. Installation & CMake Package Configuration Export\n# ==============================================================================")
set(sentencepiece_benchmark_section_marker "# ==============================================================================\n# 8. Testing & Benchmarks")
string(FIND "${sentencepiece_src_cmake_contents}" "${sentencepiece_install_section_marker}"
    sentencepiece_install_section_index)
string(FIND "${sentencepiece_src_cmake_contents}" "${sentencepiece_benchmark_section_marker}"
    sentencepiece_benchmark_section_index)
if(sentencepiece_install_section_index EQUAL -1 OR sentencepiece_benchmark_section_index EQUAL -1)
    message(FATAL_ERROR "SentencePiece installation section was not recognized.")
endif()
string(REPLACE "${sentencepiece_install_section_marker}"
    "if (SPM_IS_TOP_LEVEL)\n${sentencepiece_install_section_marker}"
    sentencepiece_src_cmake_contents "${sentencepiece_src_cmake_contents}")
string(REPLACE "${sentencepiece_benchmark_section_marker}"
    "endif()\n\n${sentencepiece_benchmark_section_marker}"
    sentencepiece_src_cmake_contents "${sentencepiece_src_cmake_contents}")

file(WRITE "${SENTENCEPIECE_SOURCE_DIR}/CMakeLists.txt"
    "${sentencepiece_root_cmake_contents}")
file(WRITE "${SENTENCEPIECE_SOURCE_DIR}/src/CMakeLists.txt"
    "${sentencepiece_src_cmake_contents}")

execute_process(
    COMMAND git diff --check
    WORKING_DIRECTORY "${SENTENCEPIECE_SOURCE_DIR}"
    RESULT_VARIABLE patch_result
)
if(NOT patch_result EQUAL 0)
    message(FATAL_ERROR "Modified SentencePiece sources failed git diff --check.")
endif()
