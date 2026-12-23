cmake_minimum_required(VERSION 3.15)
project(motion_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(motion_core motion_core.cpp)
target_link_libraries(motion_core PRIVATE ${OpenCV_LIBS})
