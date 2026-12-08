"""Shared helpers for tests that drive ``argus.graph.run_review`` with a mocked graph."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import argus.graph as graph_mod
from argus.graph import run_review
from argus.models import ReviewRequest, ReviewResponse

HEAD = "a" * 40
BASE = "b" * 40


def _scope_dict(head: str = HEAD, n: int = 1, override: str | None = None) -> dict[str, Any]:
    return {
        "base_sha": BASE,
        "head_sha": head,
        "behaviors": [{"title": f"t{i}", "files": [f"f{i}"], "depends_on": []} for i in range(n)],
        "rationale": "r",
        "override_reason": override,
    }


async def _run(
    graph_result: dict[str, Any], *, request: ReviewRequest | None = None, **kwargs: Any
) -> tuple[ReviewResponse, MagicMock, MagicMock]:
    backend = MagicMock()
    backend.upsert_completed_row = AsyncMock(return_value=SimpleNamespace(id=None))
    backend.insert_agent_runs = AsyncMock()
    graph = AsyncMock()
    graph.ainvoke.return_value = graph_result
    wt = MagicMock()
    wt.__aenter__ = AsyncMock(return_value="/tmp/wt")
    wt.__aexit__ = AsyncMock(return_value=None)
    gh = MagicMock()
    gh.get_pull_request.return_value = {"head_sha": HEAD}
    with (
        patch.object(graph_mod, "build_pipeline") as build,
        patch.object(graph_mod, "validate_history_backend_connectivity", AsyncMock()),
        patch.object(graph_mod, "get_history_backend", return_value=backend),
        patch.object(graph_mod, "resolve_history_backend_kind", return_value="sqlite"),
        patch("argus.github_client.GitHubClient", return_value=gh),
        patch.object(graph_mod, "provisioned_worktree", return_value=wt),
    ):
        build.return_value.__aenter__ = AsyncMock(return_value=graph)
        build.return_value.__aexit__ = AsyncMock(return_value=None)
        resp = await run_review(request or ReviewRequest(repo="org/repo", pr_number=7), **kwargs)
    return resp, backend, graph
