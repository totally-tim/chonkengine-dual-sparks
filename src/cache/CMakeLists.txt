add_library(chonkengine_cache STATIC
  kv_allocator.cpp
  gdn_pool_allocator.cpp
  radix_tree.cpp
  scheduler.cpp
)
chonkengine_internal_includes(chonkengine_cache)
target_include_directories(chonkengine_cache PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
