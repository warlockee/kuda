#!/usr/bin/env bash
set -euo pipefail
# Arguments: llama.cpp source, CMake build, executable path, optional mode.
root=$(realpath "$1")
lib=$(realpath "$2/bin")
src=$(dirname "$(realpath "$0")")
case ${4:-} in
    '') unit=llama_runner.cpp ;;
    --routes) unit=llama_route_prefix.cpp ;;
    --cache) unit=llama_cache.cpp ;;
    *) echo 'Choose --cache, --routes or omit the mode' >&2; exit 2 ;;
esac
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -Wall -Wextra -I"$root/include" -I"$root/ggml/include" \
    "$src/$unit" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$3"
