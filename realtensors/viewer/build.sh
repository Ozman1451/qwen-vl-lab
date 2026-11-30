#!/bin/sh
# Build the real-tensors viewer: ./build.sh <lab-page-url>
set -e
cd "$(dirname "$0")"
mkdir -p dist/kit
sed "s|__LAB_URL__|${1:-#}|" src/index.html > dist/index.html
cp ../test/test_trace.json dist/test_trace.json
cp ../notebook/qwen25vl_real_tensors.ipynb dist/kit/qwen25vl_real_tensors.json
cp ../notebook/qwen25vl_tracer.py dist/kit/qwen25vl_tracer.txt
echo "built viewer dist"
