# Source from Bash inside Ubuntu. Applies only to the current shell.
export VOLTATORCH_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export CUDA_HOME="$VOLTATORCH_HOME/cuda" CUDA_PATH="$VOLTATORCH_HOME/cuda"
source "$VOLTATORCH_HOME/targets.sh" || return $?
export PYTHONNOUSERSITE=1
# Activating another venv restores its saved PATH. Select the compiler afterwards.
source "$VOLTATORCH_HOME/venv/bin/activate"
source "$KUDA_HOME/env.sh"
_volta_prepend_path() {
    local key="$1" value="$2" old="${!1-}"
    case ":$old:" in
      *":$value:"*) ;;
      *) export "$key=$value${old:+:$old}" ;;
    esac
}
_volta_prepend_path PATH "$CUDA_HOME/bin"
_volta_prepend_path PATH "$VOLTATORCH_HOME/bin"
_volta_prepend_path LD_LIBRARY_PATH /usr/lib/wsl/lib
_volta_prepend_path LD_LIBRARY_PATH "$VOLTATORCH_HOME/deps/usr/lib/x86_64-linux-gnu"
_volta_prepend_path LD_LIBRARY_PATH "$VOLTATORCH_HOME/deps/usr/lib/x86_64-linux-gnu/openblas-pthread"
_volta_prepend_path LD_LIBRARY_PATH "$CUDA_HOME/lib"
for _volta_var in C_INCLUDE_PATH CPLUS_INCLUDE_PATH; do
    _volta_prepend_path "$_volta_var" "$VOLTATORCH_HOME/deps/usr/include/python3.12"
    _volta_prepend_path "$_volta_var" "$VOLTATORCH_HOME/deps/usr/include"
done
unset _volta_var
unset -f _volta_prepend_path

# On WSL2 the 560.94 driver here fails cuMem host IPC with NCCL 2.30.7.
# Preserve an explicit user choice. POSIX shared memory keeps two-GPU DDP working.
if [[ -z ${NCCL_CUMEM_HOST_ENABLE+x} ]] && grep -qiE 'microsoft|wsl' /proc/sys/kernel/osrelease; then
    export NCCL_CUMEM_HOST_ENABLE=0
fi
