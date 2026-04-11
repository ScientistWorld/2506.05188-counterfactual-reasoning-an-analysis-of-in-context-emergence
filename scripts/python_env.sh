#!/bin/bash
# Resolve the managed Python interpreter in clean container environments.

set -euo pipefail

export PATH="/home/user/.local/bin:/usr/local/bin:${PATH}"

resolve_python_bin() {
    local candidate
    for candidate in \
        /usr/local/uvpython/cpython-*/bin/python3.10 \
        /usr/local/uvpython/python3.10*/bin/python3.10 \
        /usr/local/uvpython/bin/python3.10 \
        /home/user/.local/bin/python3.10; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done

    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi

    if command -v uv >/dev/null 2>&1; then
        local uv_python
        uv_python="$(uv python find --managed-python 3.10 2>/dev/null || true)"
        if [ -n "${uv_python}" ] && [ -x "${uv_python}" ]; then
            echo "${uv_python}"
            return 0
        fi
    fi

    for candidate in /home/user/.local/share/uv/python/*/bin/python3.10; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done

    return 1
}

PYTHON_BIN="$(resolve_python_bin || true)"
if [ -z "${PYTHON_BIN}" ]; then
    echo "Unable to locate python3 inside the container environment." >&2
    exit 1
fi

export PYTHON_BIN
