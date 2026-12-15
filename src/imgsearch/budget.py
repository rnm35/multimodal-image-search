"""A daily spend cap for paid API calls (query understanding).

Before each call the understander asks `allows()`; after it, `charge(usd)` adds what the call
cost. Once a UTC day's spending reaches the limit, calls stop until the next day and search
falls back to the query as typed. Spending is counted in micro-dollars (integers), so the
counter never accumulates rounding error.

- `MemoryBudget`: one process, for local runs and tests.
- `DynamoBudget`: shared by every Lambda instance, one DynamoDB item per day
  (`{"day": "2026-12-15", "micro_usd": 1234, "expires": <epoch>}`), added to with an atomic
  `ADD`; old days expire by TTL.

Concurrent calls can each pass `allows()` before any of them is charged, so the cap can be
overshot by one call's cost per concurrent request: a few hundredths of a cent with Haiku.
If DynamoDB cannot be read, `allows()` says no: an outage costs rewrites, never money.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime
from typing import Any, Protocol

log = logging.getLogger(__name__)

KEEP_DAYS = 35


class Budget(Protocol):
    def allows(self) -> bool: ...
    def charge(self, usd: float) -> None: ...


def _day(now: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if now is None else now, UTC).strftime("%Y-%m-%d")


def _micro(usd: float) -> int:
    return max(0, round(usd * 1_000_000))


class MemoryBudget:
    def __init__(self, daily_limit_usd: float) -> None:
        self.limit = _micro(daily_limit_usd)
        self.spent: dict[str, int] = {}
        self._lock = threading.Lock()

    def allows(self) -> bool:
        with self._lock:
            return self.spent.get(_day(), 0) < self.limit

    def charge(self, usd: float) -> None:
        with self._lock:
            day = _day()
            self.spent[day] = self.spent.get(day, 0) + _micro(usd)


class DynamoBudget:
    def __init__(self, table: str, daily_limit_usd: float, client: Any = None) -> None:
        if client is None:
            from .aws import client as aws_client

            client = aws_client("dynamodb")
        self.client: Any = client
        self.table = table
        self.limit = _micro(daily_limit_usd)

    def spent_today(self) -> int:
        item = self.client.get_item(
            TableName=self.table,
            Key={"day": {"S": _day()}},
            ProjectionExpression="micro_usd",
            ConsistentRead=True,
        ).get("Item")
        return int(item["micro_usd"]["N"]) if item else 0

    def allows(self) -> bool:
        if self.limit <= 0:
            return False
        try:
            return self.spent_today() < self.limit
        except Exception as exc:  # closed on failure: no rewrite, no spend
            log.warning("spend budget unreadable, skipping the call: %s", type(exc).__name__)
            return False

    def charge(self, usd: float) -> None:
        amount = _micro(usd)
        if amount == 0:
            return
        try:
            self.client.update_item(
                TableName=self.table,
                Key={"day": {"S": _day()}},
                UpdateExpression="ADD micro_usd :a SET expires = if_not_exists(expires, :e)",
                ExpressionAttributeValues={
                    ":a": {"N": str(amount)},
                    ":e": {"N": str(int(time.time()) + KEEP_DAYS * 86400)},
                },
            )
        except Exception as exc:  # the call already happened; record the miss
            log.warning("could not record $%.6f of spend: %s", usd, type(exc).__name__)
