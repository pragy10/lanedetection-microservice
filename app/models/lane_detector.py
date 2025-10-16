import cv2
import numpy as np
from collections import deque
from typing import Optional, Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)

class SmoothedLane:
    def __init__(self, maxlen=4, num_y=50):
        self.history = deque(maxlen=maxlen)
        self.num_y = num_y

    def add(self, x_vals):
        if x_vals is None:
            self.history.append(None)
        else:
            arr = np.array(x_vals, dtype=float)
            if arr.shape[0] != self.num_y:
                arr = np.resize(arr, (self.num_y,))
            self.history.append(arr)

    def get_smoothed(self):
        arrays = [a for a in self.history if a is not None]
        if not arrays:
            return None
        stacked = np.vstack(arrays)
        return np.nanmean(stacked, axis=0)

class LaneInvasionTracker:
    def __init__(self, frame_width, margin=30):
        self.frame_width = frame_width
        self.margin = margin
        self.left_invasion_count = 0
        self.right_invasion_count = 0
        self.in_left_lane = False
        self.in_right_lane = False

    def update(self, left_x_at_bottom, right_x_at_bottom):
        car_x = self.frame_width // 2
        if left_x_at_bottom is None or right_x_at_bottom is None:
            self.in_left_lane = False
            self.in_right_lane = False
            return
        
        if car_x < (left_x_at_bottom - self.margin) and not self.in_left_lane:
            self.left_invasion_count += 1
            self.in_left_lane = True
        elif car_x >= (left_x_at_bottom + self.margin):
            self.in_left_lane = False
        
        if car_x > (right_x_at_bottom + self.margin) and not self.in_right_lane:
            self.right_invasion_count += 1
            self.in_right_lane = True
        elif car_x <= (right_x_at_bottom - self.margin):
            self.in_right_lane = False

class LaneDetector:
    def __init__(self, frame_shape, config: Dict):
        h, w = frame_shape[:2]
        self.h = h
        self.w = w
        self.config = config
        
        y_start = int(0.98 * h)
        y_end = int(0.60 * h)
        self.y_vals = np.linspace(y_start, y_end, config.get('num_sample_y', 50))
        
        self.left_smoothed = SmoothedLane(maxlen=config.get('history_len', 4))
        self.right_smoothed = SmoothedLane(maxlen=config.get('history_len', 4))
        self.invasion_tracker = LaneInvasionTracker(w)
        self.last_distances = (None, None)
        
        logger.info(f"LaneDetector initialized for frame size {w}x{h}")

    def adaptive_color_mask(self, frame):
        """HSV-based mask for yellow and white lanes"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        v_eq = cv2.equalizeHist(v)
        hsv[:, :, 2] = v_eq

        lower_yellow = np.array([12, 65, 70])
        upper_yellow = np.array([40, 255, 255])
        mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)

        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 60, 255])
        mask_w = cv2.inRange(hsv, lower_white, upper_white)

        mask = cv2.bitwise_or(mask_y, mask_w)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    def region_of_interest_mask(self):
        """Create polygonal ROI mask"""
        polygons = np.array([[
            (int(0.08 * self.w), self.h),
            (int(0.38 * self.w), int(0.60 * self.h)),
            (int(0.62 * self.w), int(0.60 * self.h)),
            (int(0.92 * self.w), self.h)
        ]], dtype=np.int32)
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.fillPoly(mask, polygons, 255)
        return mask

    def extract_line_points(self, lines, slope_thresh=0.35):
        """Extract left and right lane points from Hough lines"""
        if lines is None:
            return [], []
        center_x = self.w // 2
        left_pts, right_pts = [], []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1 + 1e-8)
            
            if slope < -slope_thresh and x1 < center_x and x2 < center_x:
                left_pts += [(x1, y1), (x2, y2)]
            elif slope > slope_thresh and x1 > center_x and x2 > center_x:
                right_pts += [(x1, y1), (x2, y2)]
        
        return left_pts, right_pts

    def generate_x_samples(self, pts):
        """Generate x-coordinates at sampled y-values"""
        if not pts:
            return None
        pts = np.array(pts)
        xs, ys = pts[:, 0].astype(float), pts[:, 1].astype(float)
        order = np.argsort(ys)
        ys_sorted, xs_sorted = ys[order], xs[order]
        
        if len(np.unique(ys_sorted)) < 3:
            return None
        
        x_at_y = np.interp(self.y_vals, ys_sorted, xs_sorted, left=np.nan, right=np.nan)
        min_y, max_y = ys_sorted.min(), ys_sorted.max()
        out_of_bounds = (self.y_vals < min_y) | (self.y_vals > max_y)
        x_at_y[out_of_bounds] = np.nan
        
        if np.count_nonzero(~np.isnan(x_at_y)) < self.config.get('min_points', 10):
            return None
        return x_at_y

    def safe_polyfit(self, x_vals, y_vals, deg=2):
        """Safe polynomial fitting with fallback"""
        try:
            return np.polyfit(y_vals, x_vals, deg)
        except:
            try:
                if len(y_vals) >= 2:
                    lin = np.polyfit(y_vals, x_vals, 1)
                    return np.array([0.0, lin[0], lin[1]])
            except:
                return None
        return None

    def calculate_distances(self, left_x, right_x):
        """Calculate distances from lane centers"""
        car_x = self.w // 2
        xm_per_pix_base = 3.5
        lane_width_frac = 0.68
        
        if left_x is None or right_x is None or not (np.isfinite(left_x) and np.isfinite(right_x)):
            xm_per_pix = xm_per_pix_base / (self.w * lane_width_frac)
        else:
            lane_px = abs(right_x - left_x)
            xm_per_pix = xm_per_pix_base / lane_px if lane_px > 1.0 else xm_per_pix_base / (self.w * lane_width_frac)
        
        dist_left = (car_x - left_x) * xm_per_pix if left_x and np.isfinite(left_x) else None
        dist_right = (right_x - car_x) * xm_per_pix if right_x and np.isfinite(right_x) else None
        
        return dist_left, dist_right

    def process_frame(self, frame) -> Tuple[Optional[float], Optional[float]]:
        """Process single frame and return distances"""
        mask = self.adaptive_color_mask(frame)
        blur = cv2.GaussianBlur(mask, (5, 5), 0)
        edges = cv2.Canny(blur, 45, 120)
        roi_mask = self.region_of_interest_mask()
        cropped_edges = cv2.bitwise_and(edges, roi_mask)

        lines = cv2.HoughLinesP(cropped_edges, rho=1, theta=np.pi/180, 
                               threshold=25, minLineLength=30, maxLineGap=95)
        
        left_pts, right_pts = self.extract_line_points(lines)
        left_x_samples = self.generate_x_samples(left_pts)
        right_x_samples = self.generate_x_samples(right_pts)

        self.left_smoothed.add(left_x_samples)
        self.right_smoothed.add(right_x_samples)

        left_x_avg = self.left_smoothed.get_smoothed()
        right_x_avg = self.right_smoothed.get_smoothed()

        left_x_bottom, right_x_bottom = None, None
        
        if left_x_avg is not None and np.count_nonzero(~np.isnan(left_x_avg)) >= self.config.get('min_points', 10):
            valid_idx = ~np.isnan(left_x_avg)
            y_valid, x_valid = self.y_vals[valid_idx], left_x_avg[valid_idx]
            if len(x_valid) >= 2:
                coeffs = self.safe_polyfit(x_valid, y_valid)
                if coeffs is not None:
                    left_x_bottom = float(np.polyval(coeffs, self.y_vals[0]))

        if right_x_avg is not None and np.count_nonzero(~np.isnan(right_x_avg)) >= self.config.get('min_points', 10):
            valid_idx = ~np.isnan(right_x_avg)
            y_valid, x_valid = self.y_vals[valid_idx], right_x_avg[valid_idx]
            if len(x_valid) >= 2:
                coeffs = self.safe_polyfit(x_valid, y_valid)
                if coeffs is not None:
                    right_x_bottom = float(np.polyval(coeffs, self.y_vals[0]))

        self.invasion_tracker.update(left_x_bottom, right_x_bottom)
        dist_left, dist_right = self.calculate_distances(left_x_bottom, right_x_bottom)
        self.last_distances = (dist_left, dist_right)
        
        return dist_left, dist_right
