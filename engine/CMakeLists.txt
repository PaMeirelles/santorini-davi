cmake_minimum_required(VERSION 3.20)
project(Davi_4.0.0_Sage CXX)

set(CMAKE_CXX_STANDARD 20)

# LibTorch (CUDA build). Defaults to the copy inside the santorini2025 engine repo.
set(LIBTORCH_DIR "C:/Users/rafae/CLionProjects/santorini2025/extern/libtorch" CACHE PATH "LibTorch root")
list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}")
find_package(Torch REQUIRED)

add_executable(Davi_4.0.0_Sage src/main.cpp src/board.cpp src/moves.cpp)
target_link_libraries(Davi_4.0.0_Sage PRIVATE "${TORCH_LIBRARIES}")

if(MSVC)
    target_compile_definitions(Davi_4.0.0_Sage PRIVATE NOMINMAX)
    target_compile_options(Davi_4.0.0_Sage PRIVATE /bigobj /permissive-)
    # The Windows LibTorch CUDA link drops the CUDA backend unless this symbol is forced in.
    target_link_options(Davi_4.0.0_Sage PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
endif()

# Copy LibTorch DLLs next to the executable. Sage requires its own 36-plane network.
set(DAVI_SAGE_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/../weights/sage-4.0.0/santorini_evaluator.pt" CACHE FILEPATH "Sage TorchScript network")
file(GLOB TORCH_DLLS "${LIBTORCH_DIR}/lib/*.dll")
add_custom_command(TARGET Davi_4.0.0_Sage POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:Davi_4.0.0_Sage>)
if(EXISTS "${DAVI_SAGE_MODEL}")
    add_custom_command(TARGET Davi_4.0.0_Sage POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DAVI_SAGE_MODEL}"
                    "$<TARGET_FILE_DIR:Davi_4.0.0_Sage>/santorini_evaluator.pt")
endif()
