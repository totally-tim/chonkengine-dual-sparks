# chonkengine_model: Mistral 5 Nano config, safetensors weights, state, workspace, forward, vision, runtime.
set(CHONKENGINE_MODEL_SOURCES
  config.cpp
  forward.cpp
  state.cpp
  vision_encoder.cpp
  weights.cpp
  workspace.cpp
)

if(NOT CHONKENGINE_SMOKE_ONLY)
  list(APPEND CHONKENGINE_MODEL_SOURCES
    batch_step_runner.cpp
    runtime.cpp
    step_kernels.cu
  )
endif()

add_library(chonkengine_model STATIC ${CHONKENGINE_MODEL_SOURCES})
chonkengine_cuda_target(chonkengine_model)
chonkengine_internal_includes(chonkengine_model)
target_link_libraries(chonkengine_model PUBLIC chonkengine_core chonkengine_comm chonkengine_kernels spdlog::spdlog)
