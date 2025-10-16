from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # API Settings
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Road Safety Detection API"
    
    # Model Settings
    YOLO_MODEL_PATH: str = "models/yolov8n.pt"
    FOCAL_LENGTH: int = 900
    
    # Video Processing Settings
    MAX_VIDEO_SIZE_MB: int = 100
    TEMP_DIR: str = "/tmp/road_safety"
    
    # Performance Settings
    USE_CUDA: bool = False  # Set to True if GPU available
    
    # Lane Detection Settings
    HISTORY_LEN: int = 4
    NUM_SAMPLE_Y: int = 50
    MIN_POINTS_TO_ACCEPT: int = 10
    
    # Tailgating Settings
    IOU_THRESH: float = 0.35
    CONF_THRES: float = 0.5
    IMGSZ: int = 480
    
    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()

settings = get_settings()
