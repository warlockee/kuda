# Keep the dual-target and six-target builds in separate prefixes and wheels.
_kuda_profile_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -f "$_kuda_profile_dir/.kuda-targets" ]]; then
    read -r VOLTATORCH_TARGETS < "$_kuda_profile_dir/.kuda-targets"
    read -r VOLTATORCH_TOOLCHAIN < "$_kuda_profile_dir/.kuda-compiler"
fi
unset _kuda_profile_dir
export VOLTATORCH_TARGETS="${VOLTATORCH_TARGETS:-both}"
export KUDA_HOME="${VOLTATORCH_TOOLCHAIN:-$HOME/.local/opt/kuda-volta}"
case "$VOLTATORCH_TARGETS" in
    both) export TORCH_CUDA_ARCH_LIST="7.0;7.5"
          export P="$HOME/.local/opt/pytorch-volta-2.16.0"
          export VOLTATORCH_VERSION=2.16.0+ku129.volta ;;
    all)  export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.7;8.9"
          export P="$HOME/.local/opt/pytorch-kuda-2.16.0"
          export VOLTATORCH_VERSION=2.16.0+ku129.multi ;;
    *)    echo "VOLTATORCH_TARGETS must be both or all" >&2; return 2 ;;
esac
