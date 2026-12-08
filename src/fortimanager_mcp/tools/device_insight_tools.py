"""Read-only firewall topology view and health alerts.

Both read the managed FortiGate through FortiManager. They do not change
configuration. Alerts are findings computed from live data; FortiManager
has no alert list unless its FortiAnalyzer features are enabled.
"""

import asyncio
import logging
import time
from typing import Any

from fortimanager_mcp.server import get_fmg_client, mcp
from fortimanager_mcp.tools.device_health_summary import (
    INTERFACE_MONITOR_RESOURCE,
    summarize_performance,
    unwrap_proxy,
)
from fortimanager_mcp.tools.device_insight_summary import (
    alert_counts,
    build_device_overview,
    evaluate_alerts,
    interface_index_map,
    interface_link_counts,
    latest_patch,
    static_gateways,
    summarize_device_ha,
    summarize_device_licenses,
    summarize_neighbors,
    topology_mermaid,
)
from fortimanager_mcp.tools.device_read_summary import summarize_ipsec_tunnels
from fortimanager_mcp.tools.device_status_summary import (
    decode_device_status,
    format_firmware_version,
)
from fortimanager_mcp.utils.config import get_default_adom
from fortimanager_mcp.utils.errors import client_safe_error
from fortimanager_mcp.utils.validation import validate_adom, validate_device_name

logger = logging.getLogger(__name__)

_OVERVIEW_FIELDS = [
    "name",
    "ip",
    "sn",
    "platform_str",
    "os_ver",
    "mr",
    "patch",
    "build",
    "conn_status",
    "conf_status",
    "db_status",
    "dev_status",
]


_DEVICE_FIELDS = [
    "name",
    "ip",
    "conn_status",
    "conf_status",
    "os_ver",
    "mr",
    "patch",
    "build",
    "platform_str",
]


def _get_client():
    client = get_fmg_client()
    if not client:
        raise RuntimeError("FortiManager client not initialized")
    return client


async def _proxy_results(resource: str, adom: str, device: str) -> tuple[Any, dict[str, Any] | None]:
    raw = await _get_client().proxy_call(
        action="get",
        resource=resource,
        target=[f"/adom/{adom}/device/{device}"],
    )
    return unwrap_proxy(raw)


async def _device_record(adom: str, device: str) -> dict[str, Any]:
    record = await _get_client().get(f"/dvmdb/adom/{adom}/device/{device}", fields=_DEVICE_FIELDS)
    if not isinstance(record, dict):
        return {}
    return decode_device_status(record)


@mcp.tool()
async def get_device_topology(
    adom: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Get a topology view of one FortiGate: what it is connected to.

    Combines LLDP neighbors (which switch or firewall is on each port),
    static next-hop gateways from the live route table, and IPsec peers.
    This is the firewall's own view, not a full network map.

    Args:
        adom: ADOM name (default: root)
        device: FortiManager device name

    Returns:
        links (local port, neighbor, neighbor port, neighbor IP), gateways,
        vpn_peers, and a Mermaid diagram the chat can render.
    """
    adom = adom or get_default_adom()
    try:
        adom = validate_adom(adom)
        device = validate_device_name(device or "")
        unavailable = []

        neighbors, err = await _proxy_results("/api/v2/monitor/network/lldp/neighbors", adom, device)
        if err:
            return err
        cmdb, cmdb_err = await _proxy_results(
            "/api/v2/cmdb/system/interface?format=name|devindex", adom, device
        )
        if cmdb_err:
            unavailable.append("interface names")
        interfaces, if_err = await _proxy_results(INTERFACE_MONITOR_RESOURCE, adom, device)
        if if_err:
            unavailable.append("interface addresses")
        routes, route_err = await _proxy_results("/api/v2/monitor/router/ipv4", adom, device)
        if route_err:
            unavailable.append("routes")
        ipsec, ipsec_err = await _proxy_results("/api/v2/monitor/vpn/ipsec", adom, device)
        if ipsec_err:
            unavailable.append("IPsec peers")

        record = await _device_record(adom, device)
        links = summarize_neighbors(
            neighbors,
            interface_index_map(None if cmdb_err else cmdb),
            None if if_err else interfaces,
        )
        gateways = [] if route_err else static_gateways(routes)
        vpn_peers = [] if ipsec_err else [
            {"name": t["name"], "remote_gateway": t["remote_gateway"], "status": t["status"]}
            for t in summarize_ipsec_tunnels(ipsec)
        ]
        return {
            "status": "success",
            "device": device,
            "adom": adom,
            "management_ip": record.get("ip"),
            "neighbor_count": len(links),
            "links": links,
            "gateways": gateways,
            "vpn_peers": vpn_peers,
            "mermaid": topology_mermaid(device, record.get("ip"), links, gateways, vpn_peers),
            "unavailable": unavailable,
            "note": (
                "Neighbors come from LLDP, so devices that do not send LLDP are not shown."
            ),
        }
    except Exception as e:
        logger.error("Failed to get topology for %s: %s", device, e)
        msg, code = client_safe_error(e)
        return {"status": "error", "message": msg, "error_code": code}


@mcp.tool()
async def get_device_overview(
    adom: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """One read for a FortiGate details question.

    Returns identity, firmware, connection and sync, CPU, memory, sessions,
    uptime, HA mode, and how many interfaces are up or down. It does not
    return the full device record, the interface list, policies, or licenses.

    Args:
        adom: ADOM name (default: root)
        device: FortiManager device name

    Returns:
        identity, performance, interface counts, and HA. Checks that could
        not run are listed under unavailable.
    """
    adom = adom or get_default_adom()
    try:
        adom = validate_adom(adom)
        device = validate_device_name(device or "")
        record = await _get_client().get(
            f"/dvmdb/adom/{adom}/device/{device}",
            fields=_OVERVIEW_FIELDS,
        )
        if not isinstance(record, dict) or not record:
            return {"status": "error", "message": f"Device {device} not found in ADOM {adom}"}
        record = decode_device_status(record)
        unavailable: list[str] = []

        performance, perf_err = await _proxy_results(
            "/api/v2/monitor/system/performance/status", adom, device
        )
        usage, usage_err = await _proxy_results(
            "/api/v2/monitor/system/resource/usage", adom, device
        )
        ui_state, _ui_err = await _proxy_results("/api/v2/monitor/web-ui/state", adom, device)
        if perf_err:
            unavailable.append("CPU and memory")
            perf = None
        else:
            perf = summarize_performance(
                performance,
                None if usage_err else usage,
                None if _ui_err else ui_state,
            )

        interfaces, if_err = await _proxy_results(INTERFACE_MONITOR_RESOURCE, adom, device)
        if if_err:
            unavailable.append("interface counts")
            links = None
        else:
            links = interface_link_counts(interfaces)

        ha_raw, ha_err = await _proxy_results("/api/v2/cmdb/system/ha", adom, device)
        if ha_err:
            unavailable.append("HA")
            ha = None
        else:
            ha = summarize_device_ha(ha_raw)

        return {
            "status": "success",
            "device": device,
            "adom": adom,
            **build_device_overview(record, perf, links, ha),
            "unavailable": unavailable,
            "note": (
                "Device details in one read. Interface names, policies, licenses, "
                "and logs are separate calls and are not included here."
            ),
        }
    except Exception as e:
        logger.error("Failed to get overview for %s: %s", device, e)
        msg, code = client_safe_error(e)
        return {"status": "error", "message": msg, "error_code": code}


@mcp.tool()
async def get_device_license(
    adom: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Read one FortiGate's FortiGuard and contract status.

    This is the managed firewall, not the FortiManager's own license
    (get_fmg_license). Read-only. It does not run commands from a file.

    Args:
        adom: ADOM name (default: root)
        device: FortiManager device name

    Returns:
        one row per service (name, status, expires) plus expired names.
        expires and expired_on are dates to copy as returned.
    """
    adom = adom or get_default_adom()
    try:
        adom = validate_adom(adom)
        device = validate_device_name(device or "")
        licenses, lic_err = await _proxy_results("/api/v2/monitor/license/status", adom, device)
        if lic_err:
            return lic_err
        summary = summarize_device_licenses(licenses)
        return {
            "status": "success",
            "device": device,
            "adom": adom,
            **summary,
            "note": (
                "FortiGate FortiGuard and contract status. Not the FortiManager's "
                "own license. Copy expires and expired_on as returned."
            ),
        }
    except Exception as e:
        logger.error("Failed to get license status for %s: %s", device, e)
        msg, code = client_safe_error(e)
        return {"status": "error", "message": msg, "error_code": code}


# One hung FortiGate log or FortiGuard catalog read used to keep the chat on
# "Working on your request" until the user pressed Stop (NCP-4501). Each check
# is capped, and so is the whole call: a check that does not answer is listed
# as unavailable and the next one still runs while the budget lasts. ncp-api
# allows FortiManager calls 60s, so the budget stays below that.
_ALERT_CALL_TIMEOUT_S = 15.0
_ALERT_BUDGET_S = 45.0


class _AlertBudget:
    """Cap each get_device_alerts check and the call as a whole; None means the check did not answer."""

    def __init__(self, budget_s: float, call_s: float) -> None:
        self.deadline = time.monotonic() + budget_s
        self.call_s = call_s
        self.timed_out = False

    async def run(self, awaitable):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            self.timed_out = True
            awaitable.close()
            return None
        try:
            return await asyncio.wait_for(awaitable, timeout=min(self.call_s, remaining))
        except TimeoutError:
            # Only this check is lost; the rest still run while the budget lasts.
            self.timed_out = True
            return None


@mcp.tool()
async def get_device_alerts(
    adom: str | None = None,
    device: str | None = None,
    cpu_threshold: float = 80,
    memory_threshold: float = 85,
) -> dict[str, Any]:
    """Check a FortiGate for problems and return health alerts.

    Checks: FortiManager connection and sync, CPU and memory thresholds,
    interfaces with an address but no link, IPsec tunnels down, warning or
    worse events in the system log, recent IPS and antivirus detections,
    expired FortiGuard services, and a newer FortiOS patch on the same branch.
    These are findings computed from live data, not FortiManager alerts.

    Args:
        adom: ADOM name (default: root)
        device: FortiManager device name
        cpu_threshold: CPU percent that counts as high (default 80)
        memory_threshold: Memory percent that counts as high (default 85)

    Returns:
        counts by severity (high, medium, low), alerts, and checks that
        could not run.
    """
    adom = adom or get_default_adom()
    try:
        adom = validate_adom(adom)
        device = validate_device_name(device or "")
        unavailable: list[str] = []
        budget = _AlertBudget(_ALERT_BUDGET_S, _ALERT_CALL_TIMEOUT_S)

        record = await budget.run(_device_record(adom, device))
        if not record:
            if budget.timed_out:
                return {
                    "status": "error",
                    "message": f"Timed out reading {device} from FortiManager",
                    "error_code": "timeout",
                }
            return {"status": "error", "message": f"Device {device} not found in ADOM {adom}"}

        perf = None
        outcome = await budget.run(
            _proxy_results("/api/v2/monitor/system/performance/status", adom, device)
        )
        if outcome is None or outcome[1]:
            unavailable.append("CPU and memory")
        else:
            perf = summarize_performance(outcome[0], None, None)

        interfaces = None
        if_err = True
        outcome = await budget.run(_proxy_results(INTERFACE_MONITOR_RESOURCE, adom, device))
        if outcome is None or outcome[1]:
            unavailable.append("interfaces")
        else:
            interfaces, if_err = outcome

        ipsec = None
        ipsec_err = True
        outcome = await budget.run(_proxy_results("/api/v2/monitor/vpn/ipsec", adom, device))
        if outcome is None or outcome[1]:
            unavailable.append("IPsec tunnels")
        else:
            ipsec, ipsec_err = outcome

        events = None
        event_err = True
        outcome = await budget.run(
            _proxy_results("/api/v2/log/disk/event/system?rows=200", adom, device)
        )
        if outcome is None or outcome[1]:
            unavailable.append("system log")
        else:
            events, event_err = outcome

        threat_counts: dict[str, int] = {}
        for kind, resource in (
            ("IPS", "/api/v2/log/disk/ips?rows=50"),
            ("antivirus", "/api/v2/log/disk/virus?rows=50"),
        ):
            outcome = await budget.run(_proxy_results(resource, adom, device))
            if outcome is None or outcome[1]:
                unavailable.append(f"{kind} log")
            else:
                rows = outcome[0]
                threat_counts[kind] = len(rows) if isinstance(rows, list) else 0

        licenses = None
        lic_err = True
        outcome = await budget.run(
            _proxy_results("/api/v2/monitor/license/status", adom, device)
        )
        if outcome is None or outcome[1]:
            unavailable.append("licenses")
        else:
            licenses, lic_err = outcome

        installed = format_firmware_version(record)
        newer = None
        # Version ints are decoded to words for status fields only; os_ver/mr/patch
        # stay numeric on the FMG record until _decode_status — after decode,
        # os_ver may still be int when present. Prefer the raw tuple when possible.
        raw_os = record.get("os_ver")
        raw_mr = record.get("mr")
        raw_patch = record.get("patch")
        if all(isinstance(v, int) for v in (raw_os, raw_mr, raw_patch)):
            version = (raw_os, raw_mr, raw_patch)
            try:
                catalog = await budget.run(
                    _get_client().list_available_firmware(
                        platform=record.get("platform_str"), product="FGT"
                    )
                )
                if catalog is None:
                    unavailable.append("firmware catalog")
                else:
                    newer = latest_patch(version, catalog)
            except Exception:
                unavailable.append("firmware catalog")

        findings = evaluate_alerts(
            device_record=record,
            performance=perf,
            monitor_interfaces=None if if_err else interfaces,
            tunnels=None if ipsec_err else summarize_ipsec_tunnels(ipsec),
            system_events=None if event_err else events,
            threat_counts=threat_counts,
            licenses=None if lic_err else licenses,
            newer_patch=newer,
            installed_version=installed,
            cpu_threshold=cpu_threshold,
            memory_threshold=memory_threshold,
        )
        note = (
            "Computed from live firewall data. FortiManager has no alert list "
            "unless its FortiAnalyzer features are enabled."
        )
        if budget.timed_out:
            note += (
                " Some checks were listed as unavailable because FortiManager "
                "did not answer in time."
            )
        return {
            "status": "success",
            "device": device,
            "adom": adom,
            "counts": alert_counts(findings),
            "alerts": findings,
            "unavailable": unavailable,
            "note": note,
        }
    except Exception as e:
        logger.error("Failed to get alerts for %s: %s", device, e)
        msg, code = client_safe_error(e)
        return {"status": "error", "message": msg, "error_code": code}
