if(TARGET chonkengine_text)
  add_executable(test_mistral_frontend test_mistral_frontend.cpp)
  chonkengine_internal_includes(test_mistral_frontend)
  target_link_libraries(test_mistral_frontend PRIVATE chonkengine_text chonkengine::json)
  add_test(NAME mistral_frontend COMMAND test_mistral_frontend)
endif()

if(TARGET chonkengine_serve_protocol)
  add_executable(test_serve_translate test_serve_translate.cpp)
  chonkengine_internal_includes(test_serve_translate)
  target_link_libraries(test_serve_translate PRIVATE chonkengine_serve_protocol)
  add_test(NAME serve_translate COMMAND test_serve_translate)
endif()

if(TARGET chonkengine_cache)
  add_executable(test_radix_scheduler test_radix_scheduler.cpp)
  chonkengine_internal_includes(test_radix_scheduler)
  target_link_libraries(test_radix_scheduler PRIVATE chonkengine_cache)
  add_test(NAME radix_scheduler COMMAND test_radix_scheduler)
endif()

add_executable(test_spec_policy test_spec_policy.cpp)
chonkengine_internal_includes(test_spec_policy)
add_test(NAME spec_policy COMMAND test_spec_policy)

if(TARGET chonkengine_text)
  add_executable(test_prompt_lookup
    test_prompt_lookup.cpp
    ${PROJECT_SOURCE_DIR}/src/engine/constrained_round.cpp)
  chonkengine_internal_includes(test_prompt_lookup)
  target_link_libraries(test_prompt_lookup PRIVATE chonkengine_text)
  add_test(NAME prompt_lookup COMMAND test_prompt_lookup)
endif()

add_executable(test_dsa_plan test_dsa_plan.cpp)
chonkengine_internal_includes(test_dsa_plan)
add_test(NAME dsa_plan COMMAND test_dsa_plan)

find_program(CHONKENGINE_PYTHON3 python3)
if(CHONKENGINE_PYTHON3)
  add_test(
    NAME compare_decode_score_self_test
    COMMAND "${CHONKENGINE_PYTHON3}" "${PROJECT_SOURCE_DIR}/scripts/compare_decode_score.py" --self-test
  )
endif()

if(TARGET chonkengine_constrained_round)
  add_executable(test_constrained_round test_constrained_round.cpp)
  chonkengine_internal_includes(test_constrained_round)
  target_link_libraries(test_constrained_round PRIVATE chonkengine_constrained_round)
  add_test(NAME constrained_round COMMAND test_constrained_round)
  set_tests_properties(constrained_round PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(NOT CHONKENGINE_CPU_ONLY)
  if(TARGET chonkengine_core)
    add_executable(test_safetensors_overlay test_safetensors_overlay.cpp)
    chonkengine_internal_includes(test_safetensors_overlay)
    target_link_libraries(test_safetensors_overlay PRIVATE chonkengine_core chonkengine::json)
    add_test(NAME safetensors_overlay COMMAND test_safetensors_overlay)
  endif()

  if(TARGET chonkengine_comm)
    add_executable(test_comm_cpu test_comm_cpu.cpp)
    chonkengine_internal_includes(test_comm_cpu)
    target_link_libraries(test_comm_cpu PRIVATE chonkengine_comm)
    add_test(NAME comm_cpu COMMAND test_comm_cpu)
  endif()

  if(TARGET chonkengine_kernels_wide_res AND TARGET chonkengine_kernels_linear AND
     TARGET chonkengine_kernels_moe AND TARGET chonkengine_kernels_gdp AND
     TARGET chonkengine_kernels_dsa AND TARGET chonkengine_kernels_vision AND
     TARGET chonkengine_comm)
    add_executable(test_superkernels test_superkernels.cu)
    chonkengine_internal_includes(test_superkernels)
    target_link_libraries(test_superkernels PRIVATE
      chonkengine_comm
      chonkengine_kernels_wide_res
      chonkengine_kernels_linear
      chonkengine_kernels_moe
      chonkengine_kernels_gdp
      chonkengine_kernels_dsa
      chonkengine_kernels_mtp
      chonkengine_kernels_vision
      chonkengine_kernels_head
      chonkengine_core
      CUDA::cudart)
    add_test(NAME superkernels COMMAND test_superkernels)
  endif()

  if(TARGET chonkengine_kernels_linear)
    add_executable(test_lowbit test_lowbit.cu)
    chonkengine_internal_includes(test_lowbit)
    target_link_libraries(test_lowbit PRIVATE chonkengine_kernels_linear chonkengine_core CUDA::cudart)
    add_test(NAME lowbit COMMAND test_lowbit)
  endif()

  if(TARGET chonkengine_kernels_linear AND TARGET chonkengine_kernels_gdp AND TARGET chonkengine_kernels_moe)
    add_executable(test_e2m3 test_e2m3.cu)
    chonkengine_internal_includes(test_e2m3)
    target_link_libraries(test_e2m3 PRIVATE
      chonkengine_kernels_linear
      chonkengine_kernels_gdp
      chonkengine_kernels_moe
      chonkengine_kernels_head
      chonkengine_core
      CUDA::cudart)
    add_test(NAME e2m3 COMMAND test_e2m3)
  endif()

  if(TARGET chonkengine_kernels_moe AND TARGET chonkengine_kernels_linear)
    add_executable(test_moe_prefill test_moe_prefill.cu)
    chonkengine_internal_includes(test_moe_prefill)
    target_link_libraries(test_moe_prefill PRIVATE
      chonkengine_kernels_moe
      chonkengine_kernels_linear
      chonkengine_core
      CUDA::cudart)
    add_test(NAME moe_prefill COMMAND test_moe_prefill)
  endif()

  if(TARGET chonkengine_kernels_gdp)
    add_executable(test_gdp_wave3 test_gdp_wave3.cu)
    chonkengine_internal_includes(test_gdp_wave3)
    target_link_libraries(test_gdp_wave3 PRIVATE
      chonkengine_kernels_gdp
      chonkengine_core
      CUDA::cudart)
    add_test(NAME gdp_wave3 COMMAND test_gdp_wave3)
  endif()

  if(TARGET chonkengine_model)
    add_executable(test_block_verify test_block_verify.cu)
    chonkengine_internal_includes(test_block_verify)
    target_link_libraries(test_block_verify PRIVATE chonkengine_model CUDA::cudart)
    add_test(NAME block_verify COMMAND test_block_verify)
  endif()
endif()
