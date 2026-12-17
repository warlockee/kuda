#!/usr/bin/env bash
set -euo pipefail
# Arguments: llama.cpp source directory, CMake build directory, executable path.
root=$(realpath "$1")
lib=$(realpath "$2/bin")
src=$(dirname "$(realpath "$0")")
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -I"$root/include" -I"$root/ggml/include" \
    "$src/llama_runner.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$3"
