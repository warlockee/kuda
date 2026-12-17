# Source this file in a Bash session. No driver or system compiler overrides.
export KUDA_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
case ":$PATH:" in
    *":$KUDA_HOME/bin:"*) ;;
    *) export PATH="$KUDA_HOME/bin:$PATH" ;;
esac
case ":${PYTHONPATH:-}:" in
    *":$KUDA_HOME/python:"*) ;;
    *) export PYTHONPATH="$KUDA_HOME/python${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
