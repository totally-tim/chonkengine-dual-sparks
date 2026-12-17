# Kernel areas for chonkengine-dual-sparks (Mistral 5 Nano superkernels).
add_library(chonkengine_kernels INTERFACE)
foreach(area wide_res linear moe gdp dsa mtp head vision)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${area}/CMakeLists.txt)
    add_subdirectory(${area})
    target_link_libraries(chonkengine_kernels INTERFACE chonkengine_kernels_${area})
  endif()
endforeach()
