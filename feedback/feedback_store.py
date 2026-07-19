import json
import os

from config import FEEDBACK_DIR
from feedback.feedback_models import FeedbackRecord
from utils.logger import get_logger

logger = get_logger(__name__)


class FeedbackStore:
    """Handles local JSON persistence of feedback records."""

    def __init__(self, directory: str = FEEDBACK_DIR):
        self.directory = directory
        os.makedirs(self.directory, exist_ok=True)

    def _get_path(self, feedback_id: str) -> str:
        return os.path.join(self.directory, f"{feedback_id}.json")

    def save(self, record: FeedbackRecord) -> bool:
        """Saves a FeedbackRecord to a JSON file."""
        path = self._get_path(record.feedback_id)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(record.model_dump_json(indent=4))
            logger.debug(f"Saved feedback record {record.feedback_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to save feedback {record.feedback_id}: {e}")
            return False

    def get(self, feedback_id: str) -> FeedbackRecord | None:
        """Retrieves a FeedbackRecord by ID."""
        path = self._get_path(feedback_id)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
                return FeedbackRecord(**data)
        except Exception as e:
            logger.error(f"Failed to load feedback {feedback_id}: {e}")
            return None

    def get_all(self) -> list[FeedbackRecord]:
        """Retrieves all feedback records."""
        records = []
        for filename in os.listdir(self.directory):
            if filename.endswith(".json"):
                fid = filename[:-5]
                r = self.get(fid)
                if r:
                    records.append(r)
        return records

    def delete(self, feedback_id: str) -> bool:
        """Deletes a FeedbackRecord."""
        path = self._get_path(feedback_id)
        if os.path.exists(path):
            try:
                os.remove(path)
                logger.info(f"Deleted feedback record {feedback_id}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete feedback {feedback_id}: {e}")
        return False
