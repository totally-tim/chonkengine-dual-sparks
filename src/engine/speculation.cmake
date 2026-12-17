# chonkengine_speculation: cost-model speculation controller (pure host logic).
# Included by src/engine/CMakeLists.txt.
add_library(chonkengine_speculation STATIC ${CMAKE_CURRENT_LIST_DIR}/speculation.cpp)
chonkengine_internal_includes(chonkengine_speculation)
target_include_directories(chonkengine_speculation PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
