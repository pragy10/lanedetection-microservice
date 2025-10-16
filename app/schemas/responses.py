from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime

class LaneDetectionFrame(BaseModel):
    frame_id: int
    timestamp_ms: int
    left_invasions: int
    right_invasions: int
    dist_left: Optional[float] = None
    dist_right: Optional[float] = None

class LaneDetectionResponse(BaseModel):
    status: str = "success"
    video_filename: str
    total_frames: int
    processing_time_seconds: float
    summary: Dict = Field(description="Summary statistics")
    frames: List[LaneDetectionFrame] = Field(description="Per-frame results")

class TailgatingEvent(BaseModel):
    frame_id: int
    timestamp_ms: int
    vehicle_id: int
    vehicle_type: str
    distance_m: float
    safe_distance_m: float
    is_tailgating: bool
    tailgating_duration_s: float
    bbox: List[int]

class TailgatingDetectionResponse(BaseModel):
    status: str = "success"
    video_filename: str
    total_frames: int
    processing_time_seconds: float
    summary: Dict = Field(description="Summary statistics")
    events: List[TailgatingEvent] = Field(description="Per-vehicle events")

class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str
    timestamp: datetime = Field(default_factory=datetime.now)
