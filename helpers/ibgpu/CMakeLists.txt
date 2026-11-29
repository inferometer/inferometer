cmake_minimum_required(VERSION 3.20)
project(ibgpu LANGUAGES CXX)
if(MSVC)
  # Static MSVC runtime so the shipped ibgpu.exe needs only the GPU driver's Vulkan loader, not the VC++
  # redistributable. Applies to volk too (it is fetched as a subproject below).
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(IBGPU_VERSION "0.1.0" CACHE STRING "version string reported in JSON")
include(FetchContent)

# Vulkan headers + volk (dynamic loader: loads libvulkan.so.1 / vulkan-1.dll at run time, no SDK link needed).
FetchContent_Declare(vulkan_headers GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
  GIT_TAG vulkan-sdk-1.4.357.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(vulkan_headers)
set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
FetchContent_Declare(volk GIT_REPOSITORY https://github.com/zeux/volk.git
  GIT_TAG vulkan-sdk-1.4.357.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(volk)
target_link_libraries(volk PUBLIC Vulkan::Headers)

# GLSL -> SPIR-V compiler: glslc or glslangValidator if installed; otherwise glslang is fetched and built (slow, once).
find_program(IBGPU_GLSLC glslc)
find_program(IBGPU_GLSLANG glslangValidator)
if(NOT IBGPU_GLSLC AND NOT IBGPU_GLSLANG)
  message(STATUS "ibgpu: no glslc/glslangValidator found; building glslang from source")
  set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
  set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
  set(ENABLE_CTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
  set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(glslang GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG vulkan-sdk-1.4.357.0 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(glslang)
  set(IBGPU_COMPILER $<TARGET_FILE:glslang-standalone>)
  set(IBGPU_COMPILER_DEP glslang-standalone)
  set(IBGPU_COMPILER_KIND glslang)
elseif(IBGPU_GLSLC)
  set(IBGPU_COMPILER ${IBGPU_GLSLC}) 
  set(IBGPU_COMPILER_KIND glslc)
else()
  set(IBGPU_COMPILER ${IBGPU_GLSLANG})
  set(IBGPU_COMPILER_KIND glslang)
endif()

set(SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SHADER_HEADERS)
foreach(s read:vulkan1.1 copy:vulkan1.1 fp16:vulkan1.2)
  string(REPLACE ":" ";" parts ${s})
  list(GET parts 0 name)
  list(GET parts 1 env)
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${name}.comp)
  if(IBGPU_COMPILER_KIND STREQUAL glslc)
    set(cmd ${IBGPU_COMPILER} --target-env=${env} -O -fshader-stage=compute -o ${SPV_DIR}/${name}.spv ${src})
  else()
    set(cmd ${IBGPU_COMPILER} --target-env ${env} -S comp -V -o ${SPV_DIR}/${name}.spv ${src})
  endif()
  add_custom_command(OUTPUT ${SPV_DIR}/${name}.h
    COMMAND ${cmd}
    COMMAND ${CMAKE_COMMAND} -DIN=${SPV_DIR}/${name}.spv -DOUT=${SPV_DIR}/${name}.h -DNAME=spv_${name}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake
    DEPENDS ${src} ${IBGPU_COMPILER_DEP} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake
    COMMENT "SPIR-V ${name}")
  list(APPEND SHADER_HEADERS ${SPV_DIR}/${name}.h)
endforeach()

add_executable(ibgpu main.cpp ${SHADER_HEADERS})
target_include_directories(ibgpu PRIVATE ${SPV_DIR})
target_compile_definitions(ibgpu PRIVATE IBGPU_VERSION="${IBGPU_VERSION}")
target_link_libraries(ibgpu PRIVATE volk)
if(UNIX)
  target_link_libraries(ibgpu PRIVATE ${CMAKE_DL_LIBS})
endif()
if(MSVC)
  target_compile_options(ibgpu PRIVATE /W3 /EHsc)
else()
  target_compile_options(ibgpu PRIVATE -Wall -Wextra -Wno-missing-field-initializers -O2)
endif()
install(TARGETS ibgpu RUNTIME DESTINATION bin)
