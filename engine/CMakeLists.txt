cmake_minimum_required(VERSION 3.20)
project(Davi_6.2.0_Glub CXX)

set(CMAKE_CXX_STANDARD 20)

# LibTorch (CUDA build). Defaults to the copy inside the santorini2025 engine repo.
set(LIBTORCH_DIR "C:/Users/rafae/CLionProjects/santorini2025/extern/libtorch" CACHE PATH "LibTorch root")
list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}")
find_package(Torch REQUIRED)

add_executable(Davi_6.2.0_Glub src/main.cpp src/board.cpp src/moves.cpp)
target_link_libraries(Davi_6.2.0_Glub PRIVATE "${TORCH_LIBRARIES}")

if(MSVC)
    target_compile_definitions(Davi_6.2.0_Glub PRIVATE NOMINMAX)
    target_compile_options(Davi_6.2.0_Glub PRIVATE /bigobj /permissive-)
    # The Windows LibTorch CUDA link drops the CUDA backend unless this symbol is forced in.
    target_link_options(Davi_6.2.0_Glub PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
endif()

# Copy LibTorch DLLs next to the executable. Glub uses a 40-plane network.
set(DAVI_GLUB_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/../data/glub-6.2.0-run/artifacts/glub-6.2.0/santorini_evaluator.pt" CACHE FILEPATH "Glub TorchScript network")
file(GLOB TORCH_DLLS "${LIBTORCH_DIR}/lib/*.dll")
add_custom_command(TARGET Davi_6.2.0_Glub POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:Davi_6.2.0_Glub>)
if(EXISTS "${DAVI_GLUB_MODEL}")
    add_custom_command(TARGET Davi_6.2.0_Glub POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DAVI_GLUB_MODEL}"
                    "$<TARGET_FILE_DIR:Davi_6.2.0_Glub>/santorini_evaluator.pt")
endif()
