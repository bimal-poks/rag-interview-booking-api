import json
from typing import Literal, TypedDict

from redis import Redis


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class ChatMemory:
    def __init__(self, client: Redis, limit: int, ttl_seconds: int) -> None:
        self._client = client
        self._limit = limit
        self._ttl = ttl_seconds

    def history(self, session_id: str) -> list[Message]:
        return [json.loads(item) for item in self._client.lrange(f"chat:{session_id}", 0, -1)]

    def append_turn(self, session_id: str, user: str, assistant: str) -> None:
        key = f"chat:{session_id}"
        turn: list[Message] = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        pipe = self._client.pipeline()
        pipe.rpush(key, *(json.dumps(m) for m in turn))
        pipe.ltrim(key, -self._limit, -1)
        pipe.expire(key, self._ttl)
        pipe.execute()
