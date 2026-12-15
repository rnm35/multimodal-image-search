"""The daily spend cap: counting in micro-dollars, per UTC day, shared through DynamoDB,
and closed (no paid call) when the counter cannot be read."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from imgsearch import budget as budget_module
from imgsearch.budget import DynamoBudget, MemoryBudget


def test_memory_budget_stops_at_the_limit() -> None:
    b = MemoryBudget(daily_limit_usd=0.001)
    assert b.allows()
    b.charge(0.0006)
    assert b.allows()
    b.charge(0.0004)
    assert not b.allows()


def test_memory_budget_resets_each_utc_day(monkeypatch: pytest.MonkeyPatch) -> None:
    b = MemoryBudget(daily_limit_usd=0.001)
    monkeypatch.setattr(budget_module, "_day", lambda: "2026-12-15")
    b.charge(0.002)
    assert not b.allows()
    monkeypatch.setattr(budget_module, "_day", lambda: "2026-12-16")
    assert b.allows()


@dataclass
class FakeDynamo:
    """Enough of the DynamoDB client: get_item and an ADD update on one numeric attribute."""

    items: dict[str, int] = field(default_factory=dict[str, int])
    fail: bool = False
    updates: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    def get_item(self, **kwargs: Any) -> dict[str, Any]:
        if self.fail:
            raise ConnectionError("unreachable")
        day = kwargs["Key"]["day"]["S"]
        return {"Item": {"micro_usd": {"N": str(self.items[day])}}} if day in self.items else {}

    def update_item(self, **kwargs: Any) -> dict[str, Any]:
        if self.fail:
            raise ConnectionError("unreachable")
        self.updates.append(kwargs)
        day = kwargs["Key"]["day"]["S"]
        self.items[day] = self.items.get(day, 0) + int(
            kwargs["ExpressionAttributeValues"][":a"]["N"]
        )
        return {}


def test_dynamo_budget_adds_and_checks_the_shared_counter() -> None:
    db = FakeDynamo()
    first = DynamoBudget("spend", daily_limit_usd=0.0002, client=db)
    second = DynamoBudget("spend", daily_limit_usd=0.0002, client=db)  # another instance
    assert first.allows()
    first.charge(0.00015)
    second.charge(0.00005)
    assert not first.allows()
    assert not second.allows()
    update = db.updates[0]
    assert update["TableName"] == "spend"
    assert update["ExpressionAttributeValues"][":a"] == {"N": "150"}
    assert "if_not_exists(expires" in update["UpdateExpression"]  # old days expire by TTL


def test_dynamo_budget_fails_closed() -> None:
    db = FakeDynamo(fail=True)
    b = DynamoBudget("spend", daily_limit_usd=1.0, client=db)
    assert not b.allows()
    b.charge(0.001)  # logged, not raised: the search still answers


def test_zero_cost_and_zero_limit() -> None:
    db = FakeDynamo()
    DynamoBudget("spend", 1.0, client=db).charge(0.0)
    assert db.updates == []
    assert not DynamoBudget("spend", 0.0, client=db).allows()
