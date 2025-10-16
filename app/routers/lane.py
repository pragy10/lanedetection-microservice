from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Request
from fastapi.responses import JSONResponse
import cv2
import os
import time
import logging
from typing import Dict

from app.schemas.responses import LaneDetectionResponse, LaneDetectionFrame, ErrorResponse
from app.models.lane_detector import LaneDetector
from app.utils.video_utils import save_upload_file_tmp, validate_video_file
from app.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)

def get_lane_detector(request: Request, frame_shape):
    """Get or create lane detector instance"""
    if "lane_detector" not in request.app.state.models:
        config = {
            'history_len': settings.HISTORY_LEN,
            'num_sample_y': settings.NUM_SAMPLE_Y,
            'min_points': settings.MIN_POINTS_TO_ACCEPT
        }
        request.app.state.models["lane_detector"] = LaneDetector(frame_shape, config)
        logger.info("Lane detector model loaded")
    return request.app.state.models["lane_detector"]

@router.post(
    "/lane-detection",
    response_model=LaneDetectionResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}}
)
async def detect_lanes(
    request: Request,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (MP4, AVI, MOV)")
):
    """
    Detect lane invasions and calculate distances from lane centers.
    
    - **video**: Video file to process (max 100MB)
    - Returns per-frame lane detection results with invasion counts and distances
    """
    temp_path = None
    start_time = time.time()
    
    try:
        # Validate video file
        validate_video_file(video, max_size_mb=settings.MAX_VIDEO_SIZE_MB)
        
        # Save uploaded file to temp location
        temp_path = await save_upload_file_tmp(video, settings.TEMP_DIR)
        logger.info(f"Processing video: {video.filename}")
        
        # Open video
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        # Read first frame to initialize detector
        ret, first_frame = cap.read()
        if not ret:
            cap.release()
            raise HTTPException(status_code=400, detail="Could not read video frames")
        
        # Get or create detector
        detector = get_lane_detector(request, first_frame.shape)
        
        # Reset frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Process video
        results = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            
            # Process frame
            dist_left, dist_right = detector.process_frame(frame)
            
            # Collect results
            results.append(LaneDetectionFrame(
                frame_id=frame_count,
                timestamp_ms=timestamp_ms,
                left_invasions=detector.invasion_tracker.left_invasion_count,
                right_invasions=detector.invasion_tracker.right_invasion_count,
                dist_left=dist_left,
                dist_right=dist_right
            ))
        
        cap.release()
        
        # Calculate summary
        total_left_invasions = detector.invasion_tracker.left_invasion_count
        total_right_invasions = detector.invasion_tracker.right_invasion_count
        
        processing_time = time.time() - start_time
        
        # Schedule cleanup
        if temp_path:
            background_tasks.add_task(cleanup_temp_file, temp_path)
        
        response = LaneDetectionResponse(
            video_filename=video.filename,
            total_frames=frame_count,
            processing_time_seconds=round(processing_time, 2),
            summary={
                "total_left_invasions": total_left_invasions,
                "total_right_invasions": total_right_invasions,
                "total_invasions": total_left_invasions + total_right_invasions
            },
            frames=results
        )
        
        logger.info(f"Lane detection completed in {processing_time:.2f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass

def cleanup_temp_file(file_path: str):
    """Background task to cleanup temporary files"""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temp file: {file_path}")
    except Exception as e:
        logger.error(f"Error cleaning up {file_path}: {e}")
