"""
YOLOv5n defect detection inference engine.
Uses ONNX Runtime for fast CPU inference (~0.05s on modern hardware).
Model output: [1, 25200, 7] = [cx, cy, w, h, obj_conf, cls0, cls1]
Classes: 0=flat (defect/平牙), 1=good (good/好牙)
"""
import numpy as np
import onnxruntime as ort
import cv2

MODEL_PATH = r"D:\worrkbuddyworkportation\defect_app\best_exp10.onnx"
CLASS_NAMES = {0: "flat", 1: "good"}
CLASS_LABELS_CN = {0: "平牙(缺陷)", 1: "好牙(正常)"}
INPUT_SIZE = 640


class DefectDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.conf_threshold = 0.25
        self.iou_threshold = 0.45

    def detect(self, image_bgr, conf_threshold=0.25, iou_threshold=0.45):
        """
        Run detection on a full BGR image (numpy array).
        Returns list of dicts: {x1, y1, x2, y2, conf, cls, label}
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        h, w = image_bgr.shape[:2]

        # Preprocess: resize to 640x640, normalize
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE))
        img_float = img_resized.astype(np.float32) / 255.0
        input_tensor = np.transpose(img_float, (2, 0, 1))  # HWC -> CHW
        input_tensor = np.expand_dims(input_tensor, axis=0)  # add batch dim

        # Run inference
        outputs = self.session.run(None, {self.input_name: input_tensor})
        preds = outputs[0][0]  # [25200, 7]: cx, cy, w, h, obj_conf, cls0, cls1

        # Parse predictions (model output is already sigmoid'd, in pixel coords for 640x640)
        num_preds = preds.shape[0]
        boxes = []
        for i in range(num_preds):
            cx, cy, bw, bh, obj_conf, cls0_conf, cls1_conf = preds[i]
            cls_id = 0 if cls0_conf > cls1_conf else 1
            score = obj_conf * (cls0_conf if cls_id == 0 else cls1_conf)

            if score < self.conf_threshold:
                continue

            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2

            # Scale back to original image coordinates
            x1 = x1 * w / INPUT_SIZE
            y1 = y1 * h / INPUT_SIZE
            x2 = x2 * w / INPUT_SIZE
            y2 = y2 * h / INPUT_SIZE

            boxes.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": float(score), "cls": cls_id,
                "label": CLASS_NAMES[cls_id],
                "label_cn": CLASS_LABELS_CN[cls_id]
            })

        if not boxes:
            return []

        # NMS
        boxes = self._nms(boxes)

        return boxes

    def detect_roi(self, full_image_bgr, roi_x1, roi_y1, roi_x2, roi_y2,
                   conf_threshold=0.25, iou_threshold=0.45):
        """
        Detect only within a specified ROI region.
        Much faster: only the cropped region is processed.
        Returns boxes with coordinates in the FULL image space.
        """
        h, w = full_image_bgr.shape[:2]
        roi_x1 = max(0, int(roi_x1))
        roi_y1 = max(0, int(roi_y1))
        roi_x2 = min(w, int(roi_x2))
        roi_y2 = min(h, int(roi_y2))

        if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
            return []

        roi = full_image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]

        # Detect on ROI
        boxes_roi = self.detect(roi, conf_threshold, iou_threshold)

        # Translate ROI coordinates to full image coordinates
        for box in boxes_roi:
            box["x1"] += roi_x1
            box["y1"] += roi_y1
            box["x2"] += roi_x1
            box["y2"] += roi_y1

        return boxes_roi

    def _nms(self, boxes):
        """Simple NMS implementation."""
        if len(boxes) <= 1:
            return boxes

        boxes.sort(key=lambda b: b["conf"], reverse=True)
        kept = []

        while boxes:
            best = boxes.pop(0)
            kept.append(best)

            remaining = []
            for box in boxes:
                iou = self._iou(best, box)
                if iou < self.iou_threshold:
                    remaining.append(box)
            boxes = remaining

        return kept

    def _iou(self, a, b):
        """Compute IoU between two boxes."""
        x1 = max(a["x1"], b["x1"])
        y1 = max(a["y1"], b["y1"])
        x2 = min(a["x2"], b["x2"])
        y2 = min(a["y2"], b["y2"])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
        area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
        union = area_a + area_b - inter_area

        return inter_area / union if union > 0 else 0

    def draw_results(self, image_bgr, boxes):
        """Draw detection boxes on the image."""
        result = image_bgr.copy()
        colors = {
            "flat": (0, 0, 255),   # Red for defect (flat)
            "good": (0, 255, 0),   # Green for good
        }
        for box in boxes:
            x1, y1 = int(box["x1"]), int(box["y1"])
            x2, y2 = int(box["x2"]), int(box["y2"])
            color = colors.get(box["label"], (255, 255, 0))
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            label = f"{box['label_cn']} {box['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(result, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return result


if __name__ == "__main__":
    import sys
    import time

    detector = DefectDetector()

    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path> [conf_threshold]")
        sys.exit(1)

    img_path = sys.argv[1]
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25

    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: cannot read {img_path}")
        sys.exit(1)

    t0 = time.time()
    boxes = detector.detect(img, conf_threshold=conf)
    t1 = time.time()

    print(f"Inference time: {t1 - t0:.4f}s")
    print(f"Detected {len(boxes)} objects:")
    for box in boxes:
        print(f"  {box['label_cn']}: conf={box['conf']:.4f} "
              f"bbox=({box['x1']:.0f},{box['y1']:.0f},{box['x2']:.0f},{box['y2']:.0f})")

    result = detector.draw_results(img, boxes)
    out_path = img_path.rsplit(".", 1)[0] + "_result.png"
    cv2.imwrite(out_path, result)
    print(f"Result saved to {out_path}")
