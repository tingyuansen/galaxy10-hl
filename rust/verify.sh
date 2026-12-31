#!/bin/sh
set -eu
cd "$(dirname "$0")"
python="${PYTHON:-python3}"
if [ "${REUSE_REFERENCE:-0}" != 1 ]; then
    QUERIES="${QUERIES:-128}" "$python" -B -u tools/reference.py
fi
./build.sh
run_native() {
    mode=$1
    shift
    target/release/galaxy-hl --check "$@" < target/check/images.rgb > "target/check/$mode.bin" 2> "target/check/$mode.log"
}
run_native native
run_native serial --serial
run_native refit --refit
node tools/wasm.mjs
"$python" -B tools/check.py native serial refit wasm
