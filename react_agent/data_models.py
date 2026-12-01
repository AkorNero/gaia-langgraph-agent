from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, computed_field, field_validator

FileType = Literal["none", "image", "audio", "python", "excel", "other"]

EXT_TO_TYPE: dict[str, FileType] = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".mp3": "audio",
    ".py": "python",
    ".xlsx": "excel",
}


class Task(BaseModel):
    """One question to answer. Build it from an api.Question with Task(**q.model_dump())."""

    task_id: str
    question: str
    file_path: str | None = None

    @field_validator("file_path", mode="before")
    @classmethod
    def empty_to_none(cls, v: str | None) -> str | None:
        return v or None  # the API gives "" when there's no attachment

    @computed_field
    @property
    def file_type(self) -> FileType:
        if not self.file_path:
            return "none"
        return EXT_TO_TYPE.get(Path(self.file_path).suffix.lower(), "other")


class ReactState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
