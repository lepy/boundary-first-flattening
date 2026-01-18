cmake_minimum_required(VERSION 3.15)
project(bff_python)

# Find Python
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Fetch modern pybind11
include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.11.1
)
FetchContent_MakeAvailable(pybind11)

# Python module sources
set(BFF_PYTHON_SOURCES
    src/bff_python.cpp
)

# Create Python module
pybind11_add_module(bff_core ${BFF_PYTHON_SOURCES})

# Link against BFF library
target_link_libraries(bff_core PRIVATE bff)
target_include_directories(bff_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

# Set output directory to bff package (for development)
set_target_properties(bff_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bff"
)

# Installation for scikit-build-core
install(TARGETS bff_core LIBRARY DESTINATION .)
install(FILES bff/__init__.py DESTINATION .)
