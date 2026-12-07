#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec .deps/llama/llama-server \
    -m .deps/Inkling-2-Mini-IQ4_NL.gguf --alias inkling-2-mini \
    --host 127.0.0.1 --port 8094 --ctx-size 65536 --parallel 1 \
    --reasoning off --jinja
