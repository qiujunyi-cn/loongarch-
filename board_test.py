"""
Board connection diagnostic tool.
Run this on the PC to test connectivity to the Loongson 2K0300 board server.

Usage:
  python board_test.py                     # test with defaults
  python board_test.py 192.168.137.35 9527 # custom host/port
  python board_test.py --image test.jpg    # test with an image
"""
import sys
import time

DEFAULT_HOST = "192.168.137.35"
DEFAULT_PORT = 9527


def test_connectivity(host, port):
    """Test basic TCP connectivity."""
    import socket
    print(f"Testing TCP connection to {host}:{port}...")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        sock.connect((host, port))
        sock.close()
        print("  [OK] Board server is reachable!")
        return True
    except socket.timeout:
        print("  [FAIL] Connection timed out.")
        print("  Check: Is the board powered on? Is the IP correct?")
        return False
    except ConnectionRefusedError:
        print("  [FAIL] Connection refused.")
        print("  Check: Is board_server.py running on the board?")
        return False
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def test_inference(host, port, image_path=None):
    """Test full inference pipeline with an image."""
    from board_client import BoardClient
    import cv2
    import numpy as np

    client = BoardClient(host=host, port=port)

    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            print(f"  [FAIL] Cannot read image: {image_path}")
            return False
        print(f"  Test image: {image_path} ({img.shape[1]}x{img.shape[0]})")
    else:
        # Create a simple test image (320x320 black with white rectangle)
        img = np.zeros((320, 320, 3), dtype=np.uint8)
        cv2.rectangle(img, (100, 100), (220, 220), (255, 255, 255), -1)
        print("  Using generated test image (320x320)")

    print(f"  Sending to board for inference...")
    print(f"  (This may take 60-100 seconds for INT8 inference)")

    t0 = time.time()
    try:
        detections, result_img, elapsed = client.detect(img, conf_threshold=0.25)
    except Exception as e:
        print(f"  [FAIL] Inference error: {e}")
        return False
    t1 = time.time()

    total = t1 - t0
    print(f"  [OK] Inference completed!")
    print(f"  Round-trip time: {total:.2f}s")
    print(f"  Board inference: {elapsed:.2f}s")
    print(f"  Detections: {len(detections)}")
    for d in detections:
        print(
            f"    - {d['label_cn']}: conf={d['conf']:.4f} "
            f"box=({d['x1']:.0f},{d['y1']:.0f},{d['x2']:.0f},{d['y2']:.0f})"
        )

    if result_img is not None:
        out_path = "board_test_result.png"
        cv2.imwrite(out_path, result_img)
        print(f"  Result image saved: {out_path}")

    return True


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Board connection diagnostic tool"
    )
    parser.add_argument("host", nargs="?", default=DEFAULT_HOST)
    parser.add_argument("port", nargs="?", type=int, default=DEFAULT_PORT)
    parser.add_argument("--image", "-i", type=str, default=None,
                       help="Test with a specific image file")
    parser.add_argument("--inference", "-f", action="store_true",
                       help="Run full inference test (takes 60-100s)")
    args = parser.parse_args()

    print("=" * 50)
    print("  Board Connection Diagnostic Tool")
    print("=" * 50)
    print()

    # Test 1: connectivity
    ok = test_connectivity(args.host, args.port)
    if not ok:
        print()
        print("Troubleshooting:")
        print("  1. Check board IP: run 'ip addr' or 'ifconfig' on board")
        print("  2. Check board server: python3 board_server.py")
        print("  3. Check firewall/network between PC and board")
        sys.exit(1)

    print()

    # Test 2: inference (if requested)
    if args.inference or args.image:
        print("Running inference test...")
        ok = test_inference(args.host, args.port, args.image)
        if not ok:
            print()
            print("Troubleshooting:")
            print("  1. Check detect_i8 binary exists and is executable")
            print("  2. Check weights file (yolov5n_weights_i8.bin) exists")
            print("  3. Check /tmp is writable")
            sys.exit(1)
    else:
        print("Connection test passed!")
        print("To test inference, run: python board_test.py --inference")
        print("Or:                    python board_test.py --image your_image.jpg")

    print()
    print("All tests passed!")


if __name__ == "__main__":
    main()
