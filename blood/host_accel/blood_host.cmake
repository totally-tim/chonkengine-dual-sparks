# Idempotent CMake helper wiring `libchonk_blood.a` (--rt-prefix chonk_host) into
# `chonkengine_text` and `chonkengine_kernels_head`. Safe for CPU-only, smoke, and full CUDA builds.
if(TARGET chonkengine_blood_host)
  return()
endif()

option(CHONKENGINE_USE_BLOOD "Build and link Blood v0.0.24 host/RDMA accelerators when available" ON)

add_library(chonkengine_blood_host INTERFACE)

if(CHONKENGINE_USE_BLOOD)
  find_program(CHONKENGINE_BLOOD_BIN
    NAMES blood
    HINTS "$ENV{HOME}/.blood/bin"
  )

  set(_chonk_blood_src_dir "${PROJECT_SOURCE_DIR}/blood/host_accel")
  set(_chonk_blood_out_dir "${CMAKE_BINARY_DIR}/blood_host_accel")
  set(_chonk_blood_lib     "${_chonk_blood_out_dir}/libchonk_blood.a")
  set(_chonk_blood_hdr     "${_chonk_blood_out_dir}/chonk_blood.h")
  set(_chonk_blood_prebuilt "${_chonk_blood_src_dir}/libchonk_blood.a")

  if(CHONKENGINE_BLOOD_BIN)
    set(_chonk_blood_sources
      "${_chonk_blood_src_dir}/package.blood"
      "${_chonk_blood_src_dir}/bitmask.blood"
      "${_chonk_blood_src_dir}/sam.blood"
      "${_chonk_blood_src_dir}/bpe.blood"
    )
    add_custom_command(
      OUTPUT "${_chonk_blood_lib}" "${_chonk_blood_hdr}"
      COMMAND bash "${_chonk_blood_src_dir}/build.sh"
              "${_chonk_blood_lib}" "${_chonk_blood_hdr}" "${CHONKENGINE_BLOOD_BIN}"
      DEPENDS ${_chonk_blood_sources} "${_chonk_blood_src_dir}/build.sh"
      COMMENT "Building Blood v0.0.24 host staticlib libchonk_blood.a (--rt-prefix chonk_host)"
      VERBATIM
    )
    add_custom_target(chonkengine_blood_host_build
      DEPENDS "${_chonk_blood_lib}" "${_chonk_blood_hdr}"
    )
    add_dependencies(chonkengine_blood_host chonkengine_blood_host_build)
    target_compile_definitions(chonkengine_blood_host INTERFACE CHONKENGINE_HAVE_BLOOD_HOST=1)
    target_include_directories(chonkengine_blood_host INTERFACE
      "${_chonk_blood_out_dir}"
      "${_chonk_blood_src_dir}/include"
    )
    target_link_libraries(chonkengine_blood_host INTERFACE "${_chonk_blood_lib}")
    if(UNIX)
      target_link_libraries(chonkengine_blood_host INTERFACE m ${CMAKE_DL_LIBS})
      find_package(Threads REQUIRED)
      target_link_libraries(chonkengine_blood_host INTERFACE Threads::Threads)
    endif()
    message(STATUS "chonkengine: Blood host accelerator ENABLED (${CHONKENGINE_BLOOD_BIN} -> ${_chonk_blood_lib})")
  elseif(EXISTS "${_chonk_blood_prebuilt}" AND EXISTS "${_chonk_blood_src_dir}/include/chonk_blood.h")
    target_compile_definitions(chonkengine_blood_host INTERFACE CHONKENGINE_HAVE_BLOOD_HOST=1)
    target_include_directories(chonkengine_blood_host INTERFACE "${_chonk_blood_src_dir}/include")
    target_link_libraries(chonkengine_blood_host INTERFACE "${_chonk_blood_prebuilt}")
    if(UNIX)
      target_link_libraries(chonkengine_blood_host INTERFACE m ${CMAKE_DL_LIBS})
      find_package(Threads REQUIRED)
      target_link_libraries(chonkengine_blood_host INTERFACE Threads::Threads)
    endif()
    message(STATUS "chonkengine: Blood host accelerator ENABLED (prebuilt ${_chonk_blood_prebuilt})")
  else()
    message(STATUS "chonkengine: Blood compiler not found; building C++ fallback for host_accel")
  endif()
endif()
