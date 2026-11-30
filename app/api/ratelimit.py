"""Per-IP rate limiting, in process memory.

The PRD puts this in Redis. Redis is not built yet, and the alternative -
no limit at all - means one script can drain the OpenAI key, since every
/v1/chat call costs real money.

What this is honest about:
  * it lives in one process, so it does not hold across workers or machines
  * it resets on restart
  * v1 deploys a single instance, which is the only reason that is acceptable

`RateLimiter` is deliberately a small class with one method, so a Redis
implementation can replace it without the routes changing.
"""

import time
from collections import defaultdict, deque


class RateLimiter:
    """A sliding window of request timestamps per client."""

    def __init__(self, per_minute: int, window_seconds: float = 60.0) -> None:
        self.per_minute = per_minute
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client: str, now: float | None = None) -> tuple[bool, int]:
        """Record an attempt. Returns (allowed, seconds until a slot frees).

        A rejected attempt is NOT recorded. Otherwise a client hammering the
        endpoint would keep pushing its own window forward and never recover.
        """
        moment = time.monotonic() if now is None else now
        hits = self._hits[client]
        cutoff = moment - self.window
        while hits and hits[0] <= cutoff:
            hits.popleft()

        if len(hits) >= self.per_minute:
            retry_after = max(1, int(hits[0] + self.window - moment) + 1)
            return False, retry_after

        hits.append(moment)
        return True, 0

    def reset(self) -> None:
        self._hits.clear()
