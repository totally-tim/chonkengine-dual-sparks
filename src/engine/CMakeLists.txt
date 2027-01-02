# chonkengine_engine: public Engine (include/chonkengine/engine.h) over ModelRuntime + BatchStepRunner.
add_library(chonkengine_constrained_round STATIC constrained_round.cpp)
chonkengine_internal_includes(chonkengine_constrained_round)
target_link_libraries(chonkengine_constrained_round PUBLIC chonkengine_text)

if(NOT CHONKENGINE_CPU_ONLY AND NOT CHONKENGINE_SMOKE_ONLY)
  add_library(chonkengine_engine STATIC
    engine.cpp
  )
  chonkengine_internal_includes(chonkengine_engine)
  target_include_directories(chonkengine_engine PUBLIC
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
  target_link_libraries(chonkengine_engine
    PUBLIC chonkengine_text Threads::Threads
    PRIVATE chonkengine_constrained_round chonkengine_model chonkengine_cache chonkengine_comm spdlog::spdlog CUDA::cudart)
endif()
