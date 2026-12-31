#!/bin/sh
# ear.c -> tool/pwa/ear.wasm. Needs: pip install ziglang
cd "$(dirname "$0")" && python3 -m ziglang cc -target wasm32-freestanding -mcpu=generic+simd128+bulk_memory+nontrapping_fptoint -O3 -ffast-math -nostdlib -Wl,--no-entry -Wl,-z,stack-size=262144 -Wl,--export=ear_blob,--export=ear_init,--export=ear_pcm,--export=ear_run,--export=ear_out,--export=ear_encode,--export=ear_enc -o ../tool/pwa/ear.wasm ear.c && ls -la ../tool/pwa/ear.wasm
