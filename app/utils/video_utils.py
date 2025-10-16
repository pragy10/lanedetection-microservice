import os
import shutil
import aiofiles
from fastapi import UploadFile, HTTPException
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

def validate_video_file(file: UploadFile, max_size_mb: int = 100):
    """Validate uploaded video file"""
    # Check file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    
    # Check content type
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail="File must be a video"
        )

async def save_upload_file_tmp(upload_file: UploadFile, temp_dir: str) -> str:
    """Save uploaded file to temporary location"""
    try:
        # Create temp directory if it doesn't exist
        os.makedirs(temp_dir, exist_ok=True)
        
        # Generate temp file path
        file_ext = Path(upload_file.filename).suffix
        temp_path = os.path.join(temp_dir, f"temp_{os.getpid()}_{int(time.time() * 1000)}{file_ext}")
        
        # Save file
        async with aiofiles.open(temp_path, 'wb') as out_file:
            content = await upload_file.read()
            await out_file.write(content)
        
        logger.info(f"Saved upload to: {temp_path}")
        return temp_path
        
    except Exception as e:
        logger.error(f"Error saving upload file: {e}")
        raise HTTPException(status_code=500, detail="Error saving uploaded file")

import time
