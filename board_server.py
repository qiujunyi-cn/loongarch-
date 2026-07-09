#!/usr/bin/env python3
"""
Board-side inference server for Loongson 2K0300 (久久派).
Receives JPEG images via TCP, runs C++ YOLOv5n INT8 inference engine,
returns detection results + annotated image.

Protocol:
  RECEIVE:  [4B: header_size] [JSON header] [N: JPEG bytes]
  SEND:     [4B: header_size] [JSON header] [M: PNG bytes]

JSON header (request):  {"conf": 0.25, "img_size": 12345}
JSON header (response): {"success": true, "detections": [...], "time": 60.5,
                          "img_size": 23456, "error": null}

Usage on board:
  python3 board_server.py --port 9527 --binary ./detect_i8

Author: WorkBuddy, 2026-07-08
"""
import socket
import struct
import subprocess
import json
import os
import sys
import tempfile
import argparse
import time
import re
import shutil

# ---- Configuration ----
DEFAULT_PORT = 9527
DEFAULT_BINARY = "./detect_i8"
TEMP_DIR = "/tmp"
RECV_TIMEOUT = 600          # seconds to wait for client data
INFERENCE_TIMEOUT = 600     # seconds to wait for C++ inference
MAX_IMG_SIZE = 10 * 1024 * 1024  # 10MB max input image


# ---- Utilities ----

def recv_exact(conn, size, timeout=RECV_TIMEOUT):
    """Receive exactly 'size' bytes, or return None on error/timeout."""
    conn.settimeout(timeout)
    data = b""
    while len(data) < size:
        try:
            chunk = conn.recv(min(size - len(data), 65536))
        except socket.timeout:
            print("[ERROR] recv timeout")
            return None
        if not chunk:
            print("[ERROR] connection closed by peer")
            return None
        data += chunk
    return data


def send_response(conn, success, detections, elapsed, img_data, error=None):
    """Send a structured response back to the client."""
    header = {
        "success": success,
        "detections": detections,
        "time": elapsed,
        "img_size": len(img_data) if img_data else 0,
        "error": error,
    }
    header_json = json.dumps(header).encode("utf-8")
    try:
        conn.sendall(struct.pack(">I", len(header_json)))
        conn.sendall(header_json)
        if img_data:
            conn.sendall(img_data)
    except Exception as e:
        print(f"[ERROR] send_response failed: {e}")


def send_error(conn, message):
    """Send an error response."""
    send_response(conn, False, [], 0.0, b"", error=message)


# ---- Output Parsing ----

def parse_detect_output(stdout_text):
    """
    Parse C++ detection output.
    Example lines:
      Inference time: 60.50s
      [0] flat: conf=0.858, box=(100,150,200,250)
      No detections.
    """
    detections = []
    elapsed = 0.0

    for line in stdout_text.splitlines():
        line = line.strip()

        # Extract inference time
        m = re.match(r"Inference time:\s*([\d.]+)s?", line, re.IGNORECASE)
        if m:
            elapsed = float(m.group(1))
            continue

        # Extract detection: [N] CLASS: conf=X.XXX, box=(x1,y1,x2,y2)
        m = re.match(
            r"\[\d+\]\s*(\w+)\s*:\s*conf\s*=\s*([\d.]+)\s*,\s*"
            r"box\s*=\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*"
            r"([\d.]+)\s*,\s*([\d.]+)\s*\)",
            line,
        )
        if m:
            label = m.group(1)
            conf = float(m.group(2))
            x1, y1, x2, y2 = (
                float(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
                float(m.group(6)),
            )
            detections.append(
                {
                    "label": label,
                    "label_cn": "平牙(缺陷)" if label == "flat" else "好牙(正常)",
                    "conf": conf,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    return detections, elapsed


# ---- Client Handler ----

def handle_client(conn, binary_path, work_dir):
    """Handle one TCP client connection."""
    try:
        # -- Step 1: receive header --
        size_data = recv_exact(conn, 4)
        if not size_data:
            send_error(conn, "Failed to receive header size")
            return
        header_size = struct.unpack(">I", size_data)[0]

        if header_size > 4096:
            send_error(conn, f"Header too large: {header_size}")
            return

        header_data = recv_exact(conn, header_size, timeout=30)
        if not header_data:
            send_error(conn, "Failed to receive header data")
            return

        try:
            header = json.loads(header_data.decode("utf-8"))
        except json.JSONDecodeError:
            send_error(conn, "Invalid JSON header")
            return

        conf_thresh = float(header.get("conf", 0.25))
        img_size = int(header.get("img_size", 0))

        if img_size <= 0 or img_size > MAX_IMG_SIZE:
            send_error(conn, f"Invalid image size: {img_size}")
            return

        print(f"[REQ] conf={conf_thresh:.2f}, img_size={img_size} bytes")

        # -- Step 2: receive image data --
        img_data = recv_exact(conn, img_size, timeout=30)
        if not img_data:
            send_error(conn, "Failed to receive image data")
            return

        print(f"[REQ] image received ({len(img_data)} bytes)")

        # -- Step 3: save image to temp file --
        input_path = os.path.join(
            TEMP_DIR, f"bd_input_{int(time.time())}_{os.getpid()}.jpg"
        )
        output_path = os.path.join(
            TEMP_DIR, f"bd_output_{int(time.time())}_{os.getpid()}.png"
        )

        with open(input_path, "wb") as f:
            f.write(img_data)

        # -- Step 4: run C++ inference --
        print(f"[RUN] {binary_path} {input_path} {output_path} {conf_thresh:.2f}")

        try:
            result = subprocess.run(
                [binary_path, input_path, output_path, str(conf_thresh)],
                capture_output=True,
                text=True,
                timeout=INFERENCE_TIMEOUT,
                cwd=work_dir,
                env={**os.environ, "LD_LIBRARY_PATH": work_dir},
            )
        except subprocess.TimeoutExpired:
            send_error(conn, "Inference timed out (>600s)")
            _cleanup(input_path, output_path)
            return
        except FileNotFoundError:
            send_error(conn, f"Binary not found: {binary_path}")
            _cleanup(input_path)
            return
        except Exception as e:
            send_error(conn, f"Inference error: {str(e)}")
            _cleanup(input_path, output_path)
            return

        stdout_text = result.stdout
        stderr_text = result.stderr

        print(f"[RUN] exit={result.returncode}")
        if stderr_text:
            # Only print first 300 chars of stderr
            print(f"[STDERR] {stderr_text[:300]}")

        # -- Step 5: parse results --
        detections, elapsed = parse_detect_output(stdout_text)

        n_flat = sum(1 for d in detections if d["label"] == "flat")
        n_good = sum(1 for d in detections if d["label"] == "good")
        print(
            f"[DONE] {len(detections)} detections "
            f"({n_flat} flat, {n_good} good) in {elapsed:.2f}s"
        )

        # -- Step 6: read result image --
        result_img = b""
        if os.path.exists(output_path):
            with open(output_path, "rb") as f:
                result_img = f.read()
            print(f"[IMG] result image: {len(result_img)} bytes")
        else:
            print("[IMG] no result image produced")

        # -- Step 7: send response --
        send_response(conn, True, detections, elapsed, result_img)

    except Exception as e:
        print(f"[ERROR] handle_client: {e}")
        try:
            send_error(conn, str(e))
        except Exception:
            pass
    finally:
        _cleanup(input_path if "input_path" in dir() else None,
                 output_path if "output_path" in dir() else None)


def _cleanup(*paths):
    """Remove temp files if they exist."""
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.unlink(p)
            except OSError:
                pass


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(
        description="Board inference server for YOLOv5n defect detection"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"TCP port to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--binary", type=str, default=DEFAULT_BINARY,
        help=f"Path to detect binary (default: {DEFAULT_BINARY})",
    )
    parser.add_argument(
        "--workdir", type=str, default=None,
        help="Working directory for the binary (default: binary dirname)",
    )
    args = parser.parse_args()

    # Resolve binary path
    if not os.path.isabs(args.binary):
        args.binary = os.path.abspath(args.binary)

    if not os.path.exists(args.binary):
        print(f"[FATAL] Binary not found: {args.binary}")
        sys.exit(1)

    work_dir = args.workdir or os.path.dirname(args.binary)
    print(f"[INIT] Binary: {args.binary}")
    print(f"[INIT] WorkDir: {work_dir}")

    # Check temp dir is writable
    if not os.path.isdir(TEMP_DIR):
        print(f"[FATAL] TEMP_DIR does not exist: {TEMP_DIR}")
        sys.exit(1)

    test_file = os.path.join(TEMP_DIR, ".bd_write_test")
    try:
        with open(test_file, "w") as f:
            f.write("ok")
        os.unlink(test_file)
    except OSError:
        print(f"[FATAL] TEMP_DIR not writable: {TEMP_DIR}")
        sys.exit(1)

    # Create server socket
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server.bind(("0.0.0.0", args.port))
    except OSError as e:
        print(f"[FATAL] Cannot bind to port {args.port}: {e}")
        sys.exit(1)

    server.listen(1)
    print(f"[READY] Listening on 0.0.0.0:{args.port}")
    print(f"[READY] Waiting for PC client connections...")
    print(f"[READY] Press Ctrl+C to stop.\n")

    try:
        while True:
            conn, addr = server.accept()
            print(f"\n[CONN] Client connected from {addr[0]}:{addr[1]}")
            try:
                handle_client(conn, args.binary, work_dir)
            except Exception as e:
                print(f"[ERROR] Unhandled in handler: {e}")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            print("[WAIT] Ready for next connection...\n")
    except KeyboardInterrupt:
        print("\n[EXIT] Shutting down...")
    finally:
        server.close()


if __name__ == "__main__":
    main()
