# Modified for chonkengine-dual-sparks from qwengine-dual-sparks/src/text/CMakeLists.txt. See NOTICE.
add_library(chonkengine_unicode STATIC
  unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
chonkengine_internal_includes(chonkengine_unicode)
target_compile_definitions(chonkengine_unicode PUBLIC UTF8PROC_STATIC)

include(${PROJECT_SOURCE_DIR}/blood/host_accel/blood_host.cmake)

add_library(chonkengine_text STATIC
  tokenizer.cpp
  chat_template.cpp
  prompt_layout.cpp
  tool_call_parser.cpp
  structured_output.cpp
  output_session.cpp
  suffix_automaton.cpp
  prompt_lookup.cpp
  image_processor.cpp
  frontend.cpp
)
chonkengine_internal_includes(chonkengine_text)
target_include_directories(chonkengine_text PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(chonkengine_text PUBLIC chonkengine_unicode chonkengine::json chonkengine_blood_host ${CMAKE_DL_LIBS})
