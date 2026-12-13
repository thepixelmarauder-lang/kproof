cmake_minimum_required(VERSION 3.16)
project(kproof_c_consumer LANGUAGES C)

# Point KPROOF_ROOT at your kproof repo or extracted release bundle
set(KPROOF_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH "Path to kproof root")
set(KPROOF_INCLUDE_DIR "${KPROOF_ROOT}/crates/kproof-ffi/include")
set(KPROOF_LIB_DIR "${KPROOF_ROOT}/target/release" CACHE PATH "Directory containing libkproof_ffi")

find_library(KPROOF_FFI_LIB
    NAMES kproof_ffi kproof_ffi.dll.lib
    HINTS "${KPROOF_LIB_DIR}"
    REQUIRED
)

add_executable(kproof_c_example main.c)
target_include_directories(kproof_c_example PRIVATE "${KPROOF_INCLUDE_DIR}")
target_link_libraries(kproof_c_example PRIVATE "${KPROOF_FFI_LIB}")
if(UNIX AND NOT APPLE)
    target_link_libraries(kproof_c_example PRIVATE m dl pthread)
    set_target_properties(kproof_c_example PROPERTIES
        BUILD_RPATH "${KPROOF_LIB_DIR}"
    )
endif()
