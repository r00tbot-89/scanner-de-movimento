cmake_minimum_required(VERSION 3.16)
project(motion_core_proj LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(pybind11 REQUIRED)

pybind11_add_module(motion_core MODULE ../mat/motion.cpp)
target_link_libraries(motion_core PRIVATE ${OpenCV_LIBS})
