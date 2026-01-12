"""Runtime state and context."""

from typing import Dict, List, Optional
from unistruct.config import Config


class Runtime:
    """Runtime state for pipeline execution."""
    
    def __init__(self, config: Config):
        self.config = config
        self.stage_errors: List[str] = []
        self.stages_ran: List[str] = []
        self.needs_review: bool = False
        self.metadata: Dict = {}
        self.text: Optional[str] = None
        self.chunks: List[Dict] = []
    
    def add_error(self, stage: str, error: str):
        """Add a stage error."""
        self.stage_errors.append(f"{stage}: {error}")
        self.needs_review = True
    
    def mark_stage(self, stage: str):
        """Mark a stage as completed."""
        if stage not in self.stages_ran:
            self.stages_ran.append(stage)
    
    def to_output(self) -> Dict:
        """Convert runtime state to output dictionary."""
        return {
            "text": self.text or "",
            "chunks": self.chunks,
            "metadata": self.metadata,
            "needs_review": self.needs_review,
            "stage_errors": self.stage_errors,
            "stages_ran": self.stages_ran,
        }
