"""Video metadata reported by the readers (ffprobe / OpenCV)."""

from pydantic import BaseModel, ConfigDict, Field


class VideoMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    duration_sec: float = Field(ge=0, allow_inf_nan=False)
    fps: float = Field(ge=0, allow_inf_nan=False)
    frame_count: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
