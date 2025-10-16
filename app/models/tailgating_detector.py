import cv2
import torch
import logging
from ultralytics import YOLO
from typing import List, Tuple, Dict

logger = logging.getLogger(__name__)

REAL_HEIGHTS = {
    "car": 1.5,
    "motorcycle": 1.2,
    "bus": 3.2,
    "truck": 3.0,
    "auto": 1.6
}

SAFE_DIST = {
    "car": 10,
    "motorcycle": 8,
    "bus": 20,
    "truck": 25,
    "auto": 9
}

class Track:
    def __init__(self, tid, xyxy):
        self.id = tid
        self.xyxy = xyxy
        self.last_seen = 0

class IOUTracker:
    def __init__(self, iou_thresh=0.35, max_age=10):
        self.tracks = []
        self.next_id = 0
        self.iou_thresh = iou_thresh
        self.max_age = max_age

    def iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        
        iw = max(0, inter_x2 - inter_x1)
        ih = max(0, inter_y2 - inter_y1)
        inter = iw * ih
        
        if inter == 0:
            return 0.0
        
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        
        return inter / (area_a + area_b - inter + 1e-6)

    def update(self, dets):
        for t in self.tracks:
            t.last_seen += 1

        assigned_ids = set()
        outputs = []

        for xyxy, label in dets:
            best_iou, best_track = 0.0, None
            for t in self.tracks:
                i = self.iou(xyxy, t.xyxy)
                if i > best_iou:
                    best_iou, best_track = i, t

            if best_iou >= self.iou_thresh:
                best_track.xyxy = xyxy
                best_track.last_seen = 0
                assigned_ids.add(best_track.id)
                outputs.append((best_track.id, xyxy, label))
            else:
                t = Track(self.next_id, xyxy)
                self.next_id += 1
                self.tracks.append(t)
                assigned_ids.add(t.id)
                outputs.append((t.id, xyxy, label))

        self.tracks = [
            t for t in self.tracks
            if t.last_seen <= self.max_age or t.id in assigned_ids
        ]
        return outputs

class TailgatingDetector:
    def __init__(self, model_path: str, config: Dict):
        self.model = YOLO(model_path)
        self.config = config
        self.use_cuda = config.get('use_cuda', False) and torch.cuda.is_available()
        
        if self.use_cuda:
            self.model.to("cuda")
            torch.set_float32_matmul_precision("medium")
        
        self.vehicle_labels = set(REAL_HEIGHTS.keys())
        self.vehicle_class_ids = [
            i for i, n in self.model.names.items() 
            if n.lower() in self.vehicle_labels
        ]
        
        self.tracker = IOUTracker(
            iou_thresh=config.get('iou_thresh', 0.35),
            max_age=10
        )
        
        self.tailgating_start_time = {}
        self.focal_length = config.get('focal_length', 900)
        
        logger.info(f"TailgatingDetector initialized. CUDA: {self.use_cuda}")

    def process_frame(self, frame, frame_id: int, timestamp_ms: int) -> List[Dict]:
        """Process single frame and return detections"""
        results = self.model.predict(
            frame,
            conf=self.config.get('conf_thres', 0.5),
            classes=self.vehicle_class_ids,
            imgsz=self.config.get('imgsz', 480),
            device=0 if self.use_cuda else None,
            verbose=False
        )

        dets = []
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id].lower()
                if label not in self.vehicle_labels:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                dets.append(((x1, y1, x2, y2), label))

        tracks = self.tracker.update(dets)
        
        import time
        records = []
        
        for tid, (x1, y1, x2, y2), label in tracks:
            h_pix = max(1, y2 - y1)
            real_h = REAL_HEIGHTS[label]
            distance_m = (real_h * self.focal_length) / h_pix
            is_tailgating = distance_m < SAFE_DIST[label]

            if is_tailgating:
                if tid not in self.tailgating_start_time:
                    self.tailgating_start_time[tid] = time.time()
                elapsed_time = time.time() - self.tailgating_start_time[tid]
            else:
                if tid in self.tailgating_start_time:
                    del self.tailgating_start_time[tid]
                elapsed_time = 0

            record = {
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "vehicle_id": tid,
                "vehicle_type": label,
                "distance_m": round(distance_m, 2),
                "safe_distance_m": SAFE_DIST[label],
                "is_tailgating": is_tailgating,
                "tailgating_duration_s": round(elapsed_time, 2),
                "bbox": [x1, y1, x2, y2]
            }
            records.append(record)

        return records
