#!/usr/bin/env bash
set -euo pipefail
# Arguments: llama.cpp source, CMake build, executable path, optional --routes.
root=$(realpath "$1")
lib=$(realpath "$2/bin")
src=$(dirname "$(realpath "$0")")
unit=llama_runner.cpp
if [[ ${4:-} == --routes ]]; then unit=llama_route_prefix.cpp; fi
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -I"$root/include" -I"$root/ggml/include" \
    "$src/$unit" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$3"
