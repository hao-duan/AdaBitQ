set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ZLIB REQUIRED)

add_subdirectory(
  "${CMAKE_CURRENT_LIST_DIR}/../external/cnpy"
  "${CMAKE_BINARY_DIR}/external/cnpy"
  EXCLUDE_FROM_ALL
)

add_executable(ivf_rabitq_indexing
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_indexing.cpp"
)
add_executable(ivf_rabitq_querying
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying.cpp"
)
add_executable(ivf_rabitq_querying_verify
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying_verify.cpp"
)
add_executable(ivf_rabitq_querying_verify_specified_nprobe
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying_verify_specified_nprobe.cpp"
)

add_executable(ivf_rabitq_querying_find_nprobe
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying_find_nprobe.cpp"
)

add_executable(ivf_rabitq_indexing_dynamic_bit
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_indexing_dynamic_bit.cpp"
)
add_executable(ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe.cpp"
)

add_executable(ivf_rabitq_calculate_quantization_dist
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_calculate_quantization_dist.cpp"
)

add_executable(ivf_rabitq_querying_probe
  "${CMAKE_CURRENT_LIST_DIR}/ivf_rabitq_querying_probe.cpp"
)

target_link_libraries(ivf_rabitq_calculate_quantization_dist PRIVATE cnpy ZLIB::ZLIB)

target_include_directories(ivf_rabitq_calculate_quantization_dist PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/../external/cnpy"
)

