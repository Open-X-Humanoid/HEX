#!/bin/bash
# Source with the HUMANO root as $1. Keep the model server's environment separate.
humano_eval_root="${1:?HUMANO root is required}"
if [[ -z "${HUMANO_PYTHON:-}" ]]; then
  if [[ -x "$humano_eval_root/.venv-isaac62/bin/python" ]]; then
    export HUMANO_PYTHON="$humano_eval_root/.venv-isaac62/bin/python"
  else
    export HUMANO_PYTHON="$humano_eval_root/.venv/bin/python"
  fi
fi
python_bin="$HUMANO_PYTHON"
humano_eval_lib="$(cd "$(dirname "$python_bin")/../lib" && pwd)"
if [[ -f "$humano_eval_lib/libddsc.so.0" ]]; then
  export LD_LIBRARY_PATH="$humano_eval_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
