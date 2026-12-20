"""Long-term memory.

- Write: once a chat accumulates enough unconsolidated messages, call the model once to consolidate them into one-line memories.
- Recall: before each reply, select relevant memories for the current topic and person using plain logic (no model call).
- Forgetting: memories decay in recallability over time except key facts; rows are never deleted, only deactivated manually.
- Cross-chat recall: facts remembered in any chat can be recalled in another when the topic matches.
  Set to false to restrict direct-chat memories to that same direct chat."""
from .service import MemoryService

__all__ = ["MemoryService"]
