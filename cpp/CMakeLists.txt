cmake_minimum_required(VERSION 3.16)
project(rm_armor_detect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV: ${OpenCV_VERSION}")
include_directories(${OpenCV_INCLUDE_DIRS})

# OpenCV 5: calib3d 模块改名为 opencv_calib (5.x 前是 opencv_calib3d)
if(TARGET opencv_calib)
  set(OCV_CALIB opencv_calib)
elseif(TARGET opencv_calib3d)
  set(OCV_CALIB opencv_calib3d)
else()
  message(FATAL_ERROR "找不到 calib3d 模块 (opencv_calib / opencv_calib3d)")
endif()
message(STATUS "calib module target: ${OCV_CALIB}")

# ---- ONNX Runtime (系统头/库 或 手动指定 ONNXRUNTIME_ROOT) ----
set(ONNXRUNTIME_ROOT "/usr" CACHE PATH "onnxruntime install prefix")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
          PATHS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/include/onnxruntime)
find_library(ONNXRUNTIME_LIB onnxruntime
             PATHS ${ONNXRUNTIME_ROOT}/lib ${ONNXRUNTIME_ROOT}/lib64)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "找不到 onnxruntime. 设置 -DONNXRUNTIME_ROOT=<prefix> 或装 onnxruntime-cpu")
endif()
message(STATUS "onnxruntime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "onnxruntime lib: ${ONNXRUNTIME_LIB}")

add_executable(rm_armor_detect
  src/main.cpp
  src/yolo_onnx.cpp
  src/tracker.cpp
  src/pnp_pose.cpp
  src/armor_detector.cpp
)

target_include_directories(rm_armor_detect PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(rm_armor_detect PRIVATE
  opencv_core
  opencv_imgproc
  opencv_imgcodecs
  opencv_videoio
  ${OCV_CALIB}
  ${ONNXRUNTIME_LIB}
  # onnxruntime-cpu 静态依赖 protobuf
  protobuf
)

# 有 GUI 才开窗口 (无桌面/服务器环境不用)
option(RM_ARMOR_HIGHGUI "Enable imshow windows" ON)
if(RM_ARMOR_HIGHGUI AND TARGET opencv_highgui)
  target_link_libraries(rm_armor_detect PRIVATE opencv_highgui)
  target_compile_definitions(rm_armor_detect PRIVATE RM_ARMOR_HIGHGUI)
endif()

# ---------------------------------------------------------------------
# Python 扩展模块: _armor_native (pybind11)
#   Python 层 (detect.py) import 这个模块, 调 C++ 核心
# ---------------------------------------------------------------------
option(RM_ARMOR_PYTHON "Build the Python extension (.so)" ON)
if(RM_ARMOR_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development QUIET)
  find_package(pybind11 QUIET)

  if(NOT pybind11_FOUND)
    # 没有系统 pybind11 时用 Python 包里的
    execute_process(
      COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
      OUTPUT_VARIABLE PYBIND11_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(PYBIND11_CMAKE_DIR)
      list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
      find_package(pybind11 QUIET)
    endif()
  endif()

  if(Python3_FOUND AND pybind11_FOUND)
    pybind11_add_module(_armor_native
      src/bindings.cpp
      src/yolo_onnx.cpp
      src/tracker.cpp
      src/pnp_pose.cpp
      src/armor_detector.cpp
    )
    target_include_directories(_armor_native PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${ONNXRUNTIME_INCLUDE_DIR}
    )
    target_link_libraries(_armor_native PRIVATE
      opencv_core
      opencv_imgproc
      opencv_imgcodecs
      ${OCV_CALIB}
      ${ONNXRUNTIME_LIB}
      protobuf
    )
    # 输出到项目根 (Python 直接 import)
    set_target_properties(_armor_native PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
    message(STATUS "Python 扩展: _armor_native (pybind11) 已启用")
  else()
    message(STATUS "跳过 Python 扩展 (没找到 Python3 dev 或 pybind11)")
  endif()
endif()
