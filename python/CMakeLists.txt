cmake_minimum_required(VERSION 3.12)
project(bff_python)

# Find Python
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Use pybind11 from deps/nanogui/ext/pybind11
set(PYBIND11_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../deps/nanogui/ext/pybind11")
add_subdirectory(${PYBIND11_DIR} pybind11)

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
install(TARGETS bff_core LIBRARY DESTINATION bff COMPONENT python)
