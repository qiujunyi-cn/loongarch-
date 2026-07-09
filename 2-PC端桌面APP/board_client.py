"""
Board TCP client — PC side.
Communicates with the Loongson 2K0300 inference server.

Protocol (low-level):
  Send:    [4B header_size] [JSON header] [N bytes JPEG image]
  Receive: [4B header_size] [JSON header] [M bytes PNG result image]

Author: WorkBuddy, 2026-07-08
"""
import socket
import struct
import json
import time
import cv2
import numpy as np

DEFAULT_HOST = "192.168.137.35"
DEFAULT_PORT = 9527
CONNECT_TIMEOUT = 5
RECV_TIMEOUT = 600          # matches board inference timeout


class BoardClient:
    """TCP client for the board inference server."""

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, recv_timeout=RECV_TIMEOUT):
        self.host = host
        self.port = port
        self.recv_timeout = recv_timeout
        self._sock = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def test_connection(self):
        """Quick test: can we reach the board server?"""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(CONNECT_TIMEOUT)
            sock.connect((self.host, self.port))
            sock.close()
            return True
        except Exception:
            return False

    def connect(self):
        """Open a TCP connection to the board."""
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(CONNECT_TIMEOUT)
        self._sock.connect((self.host, self.port))
        self._sock.settimeout(self.recv_timeout)

    def disconnect(self):
        """Close the TCP connection."""
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    # ------------------------------------------------------------------
    # Core detection method
    # ------------------------------------------------------------------

    def detect(self, image_bgr, conf_threshold=0.25):
        """
        Send a BGR image (numpy array) to the board for inference.

        Args:
            image_bgr: numpy uint8 BGR image (H x W x 3)
            conf_threshold: confidence threshold (0.0 - 1.0)

        Returns:
            (detections, result_img, elapsed_time)
              - detections: list of dicts with label, label_cn, conf, x1, y1, x2, y2
              - result_img: numpy BGR image with boxes drawn (from board), or None
              - elapsed_time: float, inference time in seconds

        Raises:
            ConnectionError: cannot connect to board
            TimeoutError: operation timed out
            RuntimeError: board returned an error
        """
        # -- Encode image as JPEG --
        ok, jpg_data = cv2.imencode(
            ".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]
        )
        if not ok:
            raise RuntimeError("Failed to encode image as JPEG")

        jpg_bytes = jpg_data.tobytes()

        # -- Build request header --
        header = {
            "conf": conf_threshold,
            "img_size": len(jpg_bytes),
        }
        header_json = json.dumps(header).encode("utf-8")

        # -- Send request --
        self.connect()
        try:
            # Send header
            self._sock.sendall(struct.pack(">I", len(header_json)))
            self._sock.sendall(header_json)
            # Send image data
            self._sock.sendall(jpg_bytes)

            # -- Receive response header --
            header_size_data = self._recv_exact(4)
            header_size = struct.unpack(">I", header_size_data)[0]

            if header_size > 65536:
                raise RuntimeError(f"Response header too large: {header_size}")

            header_data = self._recv_exact(header_size)
            response = json.loads(header_data.decode("utf-8"))

            if not response.get("success"):
                raise RuntimeError(response.get("error", "Board inference failed"))

            # -- Receive result image --
            img_size = response.get("img_size", 0)
            result_img = None
            if img_size > 0:
                img_data = self._recv_exact(img_size)
                np_arr = np.frombuffer(img_data, np.uint8)
                result_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            detections = response.get("detections", [])
            elapsed = response.get("time", 0.0)

            return detections, result_img, elapsed

        finally:
            self.disconnect()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _recv_exact(self, size):
        """Receive exactly 'size' bytes from the socket."""
        data = b""
        while len(data) < size:
            try:
                chunk = self._sock.recv(min(size - len(data), 65536))
            except socket.timeout:
                raise TimeoutError(
                    "Board connection timed out — inference may still be running"
                )
            if not chunk:
                raise ConnectionError("Board closed connection unexpectedly")
            data += chunk
        return data


# ------------------------------------------------------------------
# Quick self-test
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python board_client.py <image_path> [host] [port] [conf]")
        sys.exit(1)

    img_path = sys.argv[1]
    host = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_HOST
    port = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_PORT
    conf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25

    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: cannot read {img_path}")
        sys.exit(1)

    client = BoardClient(host=host, port=port)

    print(f"Testing connection to {host}:{port}...")
    if not client.test_connection():
        print("FAILED: Cannot connect to board server.")
        print("Make sure board_server.py is running on the board.")
        sys.exit(1)
    print("OK: Board server is reachable.")

    print(f"Sending image ({img.shape[1]}x{img.shape[0]})...")
    t0 = time.time()
    detections, result_img, elapsed = client.detect(img, conf_threshold=conf)
    t1 = time.time()

    print(f"\n=== Results ===")
    print(f"Total round-trip: {t1 - t0:.2f}s")
    print(f"Board inference:  {elapsed:.2f}s")
    print(f"Detections: {len(detections)}")
    for d in detections:
        print(
            f"  {d['label_cn']}: conf={d['conf']:.4f} "
            f"box=({d['x1']:.0f},{d['y1']:.0f},{d['x2']:.0f},{d['y2']:.0f})"
        )

    if result_img is not None:
        out_path = img_path.rsplit(".", 1)[0] + "_board_result.png"
        cv2.imwrite(out_path, result_img)
        print(f"Result image saved: {out_path}")
