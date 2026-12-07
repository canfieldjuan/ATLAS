"""B2B Churn Intelligence MCP Server -- main entry point.

Usage:
    python -m atlas_brain.mcp.b2b                  # stdio
    python -m atlas_brain.mcp.b2b --sse             # SSE HTTP transport
    python -m atlas_brain.mcp.b2b_churn_server      # backward compat (deprecated)
"""

import sys

from mcp.server.fastmcp import FastMCP
from atlas_brain.mcp._shared_database import shared_database_lifespan

from ._shared import logger


_lifespan = shared_database_lifespan()


mcp = FastMCP(
    "atlas-b2b-churn",
    instructions=(
        "B2B churn intelligence server for Atlas. "
        "Query vendor churn signals, search enriched reviews, read intelligence "
        "reports, identify high-intent companies, monitor pipeline health, "
        "manage scrape targets, view blog posts, and list affiliate partners. "
        "Data sourced from 16 review sites: G2, Capterra, TrustRadius, Reddit, "
        "Gartner, GetApp, GitHub, HackerNews, PeerSpot, ProductHunt, Quora, "
        "RSS, StackOverflow, TrustPilot, Twitter/X, YouTube."
    ),
    lifespan=_lifespan,
)

# Register all domain modules
from . import signals  # noqa: E402, F401
from . import reviews  # noqa: E402, F401
from . import reports  # noqa: E402, F401
from . import products  # noqa: E402, F401
from . import displacement  # noqa: E402, F401
from . import vendor_history  # noqa: E402, F401
from . import vendor_registry  # noqa: E402, F401
from . import scrape_targets  # noqa: E402, F401
from . import pipeline  # noqa: E402, F401
from . import corrections  # noqa: E402, F401
from . import calibration  # noqa: E402, F401
from . import webhooks  # noqa: E402, F401
from . import crm_events  # noqa: E402, F401
from . import content  # noqa: E402, F401
from . import cross_vendor  # noqa: E402, F401
from . import evidence  # noqa: E402, F401
from . import write_intelligence  # noqa: E402, F401


def _apply_tool_gating(server):
    """Remove tools from groups not listed in config.

    Reads ATLAS_B2B_CHURN_MCP_TOOL_GROUPS (comma-separated group names or 'all').
    After all domain modules register their tools at import time, this function
    removes tools belonging to disabled groups.  Zero changes to tool functions.
    """
    from ._shared import TOOL_GROUPS

    try:
        from atlas_brain.config import settings
        raw = settings.b2b_churn.mcp_tool_groups
    except Exception:
        raw = "all"

    raw = raw.strip().lower()
    if raw == "all" or not raw:
        return

    enabled_groups = {g.strip() for g in raw.split(",") if g.strip()}

    tools_to_remove: list[str] = []
    for group_name, tool_names in TOOL_GROUPS.items():
        if group_name not in enabled_groups:
            tools_to_remove.extend(tool_names)

    removed = 0
    for name in tools_to_remove:
        try:
            server.remove_tool(name)
            removed += 1
        except Exception:
            pass  # tool may not exist (e.g. write_intelligence tools not yet registered)

    if removed:
        logger.info("B2B MCP tool gating: removed %d tools, enabled groups: %s", removed, enabled_groups)


_apply_tool_gating(mcp)


def main():
    transport = "sse" if "--sse" in sys.argv else "stdio"
    if transport == "sse":
        from atlas_brain.config import settings
        from atlas_brain.mcp._shared_database import run_http_with_shared_database
        from atlas_brain.mcp.auth import sse_uvicorn_config

        mcp.settings.host = settings.mcp.host
        mcp.settings.port = settings.mcp.b2b_churn_port
        run_http_with_shared_database(
            sse_uvicorn_config(mcp, settings.mcp.host, settings.mcp.b2b_churn_port)
        )
    else:
        from atlas_brain.mcp._shared_database import run_stdio_with_shared_database

        run_stdio_with_shared_database(mcp)


if __name__ == "__main__":
    main()
