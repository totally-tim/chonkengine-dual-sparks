# Each component directory owns its CMakeLists.txt and defines the targets named here.
#   core     -> chonkengine_core
#   comm     -> chonkengine_comm
#   cache    -> chonkengine_cache
#   kernels  -> chonkengine_kernels (INTERFACE over chonkengine_kernels_<area>)
#   text     -> chonkengine_text
#   model    -> chonkengine_model
#   engine   -> chonkengine_engine
#   serve    -> chonkengine_serve

if(CHONKENGINE_CPU_ONLY)
  set(_components text cache engine serve)
elseif(CHONKENGINE_SMOKE_ONLY)
  set(_components core comm cache kernels text model engine)
else()
  set(_components core comm cache kernels text model engine serve)
endif()

foreach(component IN LISTS _components)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${component}/CMakeLists.txt)
    add_subdirectory(${component})
  endif()
endforeach()
