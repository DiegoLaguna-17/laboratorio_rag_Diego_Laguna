import json
import logging
from typing import Any

import redis

from app.config import get_settings

logger = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(self):
        self.settings = get_settings()
        self.client = redis.from_url(self.settings.redis_url, decode_responses=True)

    def _key(self, session_id: str) -> str:
        return f"rag:memory:{session_id}"

    def get_history(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        limit = limit or self.settings.max_history_messages
        logger.info("redis_history_lrange_start session_id=%s limit=%s", session_id, limit)
        rows = self.client.lrange(self._key(session_id), -limit, -1)
        history = [json.loads(row) for row in rows]
        logger.info("redis_history_lrange_done session_id=%s messages=%s", session_id, len(history))
        return history

    def add_message(self, session_id: str, role: str, content: str) -> None:
        key = self._key(session_id)
        logger.info("redis_memory_append_start session_id=%s role=%s content_size=%s", session_id, role, len(content))
        self.client.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        self.client.ltrim(key, -50, -1)
        logger.info("redis_memory_append_done session_id=%s role=%s", session_id, role)

    def clear(self, session_id: str) -> int:
        return self.client.delete(self._key(session_id))
