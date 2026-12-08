"""NCP-4501: a hung alert check returns instead of spinning the chat."""

import asyncio

import pytest
from unittest.mock import AsyncMock, patch

from fortimanager_mcp.tools import device_insight_tools
from fortimanager_mcp.tools.device_insight_tools import _AlertBudget


@pytest.mark.asyncio
async def test_one_timeout_does_not_skip_the_later_checks() -> None:
    budget = _AlertBudget(budget_s=1.0, call_s=0.05)

    async def slow():
        await asyncio.sleep(1)
        return "slow"

    async def later():
        return "later"

    assert await budget.run(slow()) is None
    assert budget.timed_out is True
    assert await budget.run(later()) == "later"


@pytest.mark.asyncio
async def test_a_spent_budget_skips_the_remaining_checks() -> None:
    budget = _AlertBudget(budget_s=0.05, call_s=1.0)

    async def slow():
        await asyncio.sleep(1)

    async def later():
        return "later"

    assert await budget.run(slow()) is None
    assert await budget.run(later()) is None


@pytest.mark.asyncio
async def test_get_device_alerts_returns_when_a_proxy_does_not_answer() -> None:
    client = AsyncMock()
    client.get = AsyncMock(
        return_value={
            "name": "fgt-lab-29",
            "ip": "10.20.11.29",
            "conn_status": "up",
            "conf_status": "insync",
            "os_ver": 7,
            "mr": 0,
            "patch": 12,
            "build": 523,
            "platform_str": "FortiGate-VM64",
        }
    )

    async def hang(**kwargs):
        await asyncio.sleep(5)

    client.proxy_call = hang
    client.list_available_firmware = AsyncMock(return_value=[])

    started = asyncio.get_event_loop().time()
    with (
        patch.object(device_insight_tools, "get_fmg_client", return_value=client),
        patch.object(device_insight_tools, "_ALERT_CALL_TIMEOUT_S", 0.05),
        patch.object(device_insight_tools, "_ALERT_BUDGET_S", 1.0),
    ):
        result = await device_insight_tools.get_device_alerts(adom="root", device="fgt-lab-29")
    elapsed = asyncio.get_event_loop().time() - started

    assert elapsed < 1.0
    assert result["status"] == "success"
    assert result["device"] == "fgt-lab-29"
    assert "CPU and memory" in result["unavailable"]
    assert "licenses" in result["unavailable"]
    # The catalog answers, so a hung log read before it does not cost the firmware check.
    assert "firmware catalog" not in result["unavailable"]
    assert client.list_available_firmware.await_count == 1
    assert "did not answer in time" in result["note"]
