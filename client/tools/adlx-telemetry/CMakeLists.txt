cmake_minimum_required(VERSION 3.20)
project(adlx-telemetry LANGUAGES CXX)

# adlx-telemetry is a Windows-only helper. It links no AMD import library: amdadlx64.dll is loaded
# at runtime, so building needs only the ADLX SDK headers.
if(NOT WIN32)
  message(FATAL_ERROR "adlx-telemetry builds on Windows only (ADLX is a Windows API)")
endif()

set(ADLX_SDK "" CACHE PATH "ADLX SDK root (the directory that contains SDK/Include)")
if(NOT ADLX_SDK)
  message(FATAL_ERROR "Set -DADLX_SDK=<path> to the extracted ADLX SDK (e.g. C:/ADLX/SDK-v2.0)")
endif()
if(NOT EXISTS "${ADLX_SDK}/SDK/Include/ADLX.h")
  message(FATAL_ERROR "${ADLX_SDK}/SDK/Include/ADLX.h not found; ADLX_SDK must be the SDK root")
endif()

add_executable(adlx-telemetry main.cpp)
target_include_directories(adlx-telemetry PRIVATE "${ADLX_SDK}/SDK/Include")
target_compile_features(adlx-telemetry PRIVATE cxx_std_17)
target_compile_definitions(adlx-telemetry PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)

if(MSVC)
  target_compile_options(adlx-telemetry PRIVATE /W4 /permissive-)
else()
  target_compile_options(adlx-telemetry PRIVATE -Wall -Wextra)
endif()

set_target_properties(adlx-telemetry PROPERTIES OUTPUT_NAME "adlx-telemetry")
