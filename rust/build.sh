#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .toolchain/bin/cargo ]; then
    export PATH="$PWD/.toolchain/bin:$PATH" CARGO_HOME="$PWD/.toolchain/cargo"
fi
RUSTFLAGS="${NATIVE_FLAGS:--C target-cpu=native}" cargo build --offline --release
RUSTFLAGS="-C target-feature=+simd128" cargo build --offline --lib --release --target wasm32-unknown-unknown
node tools/package.mjs
if [ "${1:-}" = "--site" ] && [ -f ../galaxy10/page.py ]; then
    mkdir -p ../docs
    cp Galaxy10.html ../docs/index.html
fi
