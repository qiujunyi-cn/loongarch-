#!/bin/bash
# start_board_server.sh
# Run this on the Loongson 2K0300 board to start the inference server.
#
# Usage:
#   chmod +x start_board_server.sh
#   ./start_board_server.sh
#
# Or with custom options:
#   ./start_board_server.sh --port 9527 --binary ./detect_i8
#
# Make sure detect_i8 and yolov5n_weights_i8.bin are in the same directory.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BINARY="${SCRIPT_DIR}/detect_i8"

if [ ! -f "$BINARY" ]; then
    echo "ERROR: Binary not found: $BINARY"
    echo "Please place detect_i8 in: $SCRIPT_DIR"
    exit 1
fi

echo "=== Board Inference Server ==="
echo "Binary:  $BINARY"
echo "WorkDir: $SCRIPT_DIR"
echo ""

python3 "${SCRIPT_DIR}/board_server.py" \
    --binary "$BINARY" \
    --workdir "$SCRIPT_DIR" \
    "$@"
