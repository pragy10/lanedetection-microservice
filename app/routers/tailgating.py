from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Request
import cv2
import os
import time
import logging

from app.schemas.responses import TailgatingDetectionResponse, TailgatingEvent, ErrorResponse
from app.models.tailgating_detector import TailgatingDetector
from app.utils.video_utils import save_upload_file_tmp, validate_video_file
from app.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)

def get_tailgating_detector(request: Request):
    """Get or create tailgating detector instance"""
    if "tailgating_detector" not in request.app.state.models:
        config = {
            'use_cuda': settings.USE_CUDA,
            'conf_thres': settings.CONF_THRES,
            'imgsz': settings.IMGSZ,
            'iou_thresh': settings.IOU_THRESH,
            'focal_length': settings.FOCAL_LENGTH
        }
        request.app.state.models["tailgating_detector"] = TailgatingDetector(
            settings.YOLO_MODEL_PATH,
            config
        )
        logger.info("Tailgating detector model loaded")
    return request.app.state.models["tailgating_detector"]

@router.post(
    "/tailgating-detection",
    response_model=TailgatingDetectionResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}}
)
async def detect_tailgating(
    request: Request,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (MP4, AVI, MOV)")
):
    """
    Detect tailgating vehicles and calculate safe distances.
    
    - **video**: Video file to process (max 100MB)
    - Returns per-vehicle tailgating events with distances and durations
    """
    temp_path = None
    start_time = time.time()
    
    try:
        # Validate video file
        validate_video_file(video, max_size_mb=settings.MAX_VIDEO_SIZE_MB)
        
        # Save uploaded file
        temp_path = await save_upload_file_tmp(video, settings.TEMP_DIR)
        logger.info(f"Processing video: {video.filename}")
        
        # Get detector
        detector = get_tailgating_detector(request)
        
        # Open video
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        # Process video
        all_events = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            
            # Resize for processing
            frame = cv2.resize(frame, (960, 540))
            
            # Process frame
            events = detector.process_frame(frame, frame_count, timestamp_ms)
            all_events.extend(events)
        
        cap.release()
        
        # Calculate summary
        tailgating_events = [e for e in all_events if e['is_tailgating']]
        unique_vehicles = len(set(e['vehicle_id'] for e in all_events))
        unique_tailgaters = len(set(e['vehicle_id'] for e in tailgating_events))
        
        processing_time = time.time() - start_time
        
        # Schedule cleanup
        if temp_path:
            background_tasks.add_task(cleanup_temp_file, temp_path)
        
        response = TailgatingDetectionResponse(
            video_filename=video.filename,
            total_frames=frame_count,
            processing_time_seconds=round(processing_time, 2),
            summary={
                "total_vehicles_detected": unique_vehicles,
                "vehicles_tailgating": unique_tailgaters,
                "total_tailgating_events": len(tailgating_events),
                "vehicle_types": list(set(e['vehicle_type'] for e in all_events))
            },
            events=[TailgatingEvent(**e) for e in all_events]
        )
        
        logger.info(f"Tailgating detection completed in {processing_time:.2f}s")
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
