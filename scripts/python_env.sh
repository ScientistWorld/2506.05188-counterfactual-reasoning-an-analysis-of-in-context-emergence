#!/bin/bash
# Resolve the runtime Python interpreter in clean container environments.

set -euo pipefail

export PATH="${HOME:-/home/user}/.local/bin:/usr/local/bin:${PATH}"

resolve_python_bin() {
    local candidate
    for candidate in \
        /opt/conda/bin/python \
        /usr/bin/python3 \
        /usr/local/bin/python3 \
        /usr/bin/python \
        /usr/local/bin/python; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done

    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi

    return 1
}

PYTHON_BIN="$(resolve_python_bin || true)"
if [ -z "${PYTHON_BIN}" ]; then
    echo "Unable to locate python3 inside the container environment." >&2
    exit 1
fi

export PYTHON_BIN
