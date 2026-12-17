# Modified for chonkengine from cinference:src/serve/CMakeLists.txt @ 383e5db. See NOTICE.
# chonkengine_serve_protocol: engine-independent OpenAI wire handling, option parsing, transport and
# app helpers (tests and the apps link it).
add_library(chonkengine_serve_protocol STATIC
  cli_common.cpp
  serve_options.cpp
  request_validation.cpp
  openai_common.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  translate.cpp
  generation_outcome.cpp
  http_transport.cpp
  app_support.cpp
)
chonkengine_internal_includes(chonkengine_serve_protocol)
target_include_directories(chonkengine_serve_protocol PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(chonkengine_serve_protocol
  PUBLIC chonkengine_text Threads::Threads chonkengine::json chonkengine::httplib spdlog::spdlog)

# chonkengine_serve: the HTTP server and generation service over the Engine.
if(TARGET chonkengine_engine)
  add_library(chonkengine_serve STATIC
    generation_service.cpp
    http_server.cpp
    openai_chat_http.cpp
  )
  chonkengine_internal_includes(chonkengine_serve)
  target_link_libraries(chonkengine_serve PUBLIC chonkengine_serve_protocol chonkengine_engine)
endif()
