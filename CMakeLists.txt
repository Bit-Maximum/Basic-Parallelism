cmake_minimum_required(VERSION 3.28)
project(Parallelism)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP)

add_executable(Parallelism
        main.cpp
)
