"""Unit tests for _fetch_pr_diff_and_description in graph.py."""

from __future__ import annotations

import importlib
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from argus.models import ReviewRequest

_GH_CLIENT_CLASS = "argus.github_client.GitHubClient"


def _make_request(
    *,
    repo: str = "org/repo",
    pr_number: int = 0,
    sha: str | None = None,
    base_ref: str | None = None,
) -> ReviewRequest:
    """Build a ReviewRequest for testing."""
    return ReviewRequest(repo=repo, pr_number=pr_number, sha=sha, base_ref=base_ref)


def _reload_graph():
    """Force-reload graph module to pick up patches on lazy imports."""
    mod = "argus.graph"
    if mod in sys.modules:
        importlib.reload(sys.modules[mod])
    from argus.graph import _fetch_pr_diff_and_description

    return _fetch_pr_diff_and_description


class TestFetchPrDiffPRMode:
    """Tests for _fetch_pr_diff_and_description in PR-number mode."""

    @pytest.mark.asyncio
    async def test_pr_mode_calls_get_compare_diff(self) -> None:
        """PR mode uses get_compare_diff with base_branch and head_sha from PR metadata."""
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {
            "base_branch": "main",
            "head_sha": "abc123def456",
            "body": "My PR description",
        }
        mock_gh.get_compare_diff.return_value = "diff --git a/f.py b/f.py\n+new"

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            diff, description, head_sha, base_branch, _ = await fn(_make_request(pr_number=42))

        assert diff == "diff --git a/f.py b/f.py\n+new"
        assert description == "My PR description"
        assert head_sha == "abc123def456"
        assert base_branch == "main"
        mock_gh.get_compare_diff.assert_called_once_with(
            "org/repo", "main", "abc123def456", max_lines=5000
        )

    @pytest.mark.asyncio
    async def test_pr_mode_extracts_description(self) -> None:
        """PR mode returns the PR body as description."""
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {
            "base_branch": "main",
            "head_sha": "abcdef1234567890",
            "body": "## Summary\nThis fixes a bug.",
        }
        mock_gh.get_compare_diff.return_value = "diff content"

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            _, description, _, _, _ = await fn(_make_request(pr_number=42))

        assert description == "## Summary\nThis fixes a bug."

    @pytest.mark.asyncio
    async def test_pr_mode_description_none_becomes_empty(self) -> None:
        """PR mode handles None body gracefully."""
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {
            "base_branch": "main",
            "head_sha": "abcdef1234567890",
            "body": None,
        }
        mock_gh.get_compare_diff.return_value = "diff"

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            _, description, _, _, _ = await fn(_make_request(pr_number=42))

        assert description == ""

    @pytest.mark.asyncio
    async def test_pr_mode_rejects_dotdot_in_base_branch(self) -> None:
        """PR mode rejects '..' injection in base_branch."""
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {
            "base_branch": "main/../evil",
            "head_sha": "abcdef1234567890",
            "body": "",
        }

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="Invalid base_branch"):
                await fn(_make_request(pr_number=42))

    @pytest.mark.asyncio
    async def test_pr_mode_rejects_non_hex_head_sha(self) -> None:
        """PR mode rejects non-hex characters in head_sha."""
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {
            "base_branch": "main",
            "head_sha": "not-a-valid-sha!",
            "body": "",
        }

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="Invalid head_sha"):
                await fn(_make_request(pr_number=42))


class TestFetchPrDiffSHAMode:
    """Tests for _fetch_pr_diff_and_description in SHA mode."""

    @pytest.mark.asyncio
    async def test_sha_mode_calls_get_compare_diff(self) -> None:
        """SHA mode calls get_compare_diff with request.base_ref and request.sha."""
        mock_gh = MagicMock()
        mock_gh.get_compare_diff.return_value = "diff --git a/f.py b/f.py\n+sha mode"

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            diff, description, head_sha, base_branch, _ = await fn(
                _make_request(sha="abc123def456", base_ref="main")
            )

        assert diff == "diff --git a/f.py b/f.py\n+sha mode"
        assert description == ""
        assert head_sha == "abc123def456"
        assert base_branch == "main"
        mock_gh.get_compare_diff.assert_called_once_with(
            "org/repo", "main", "abc123def456", max_lines=5000
        )

    @pytest.mark.asyncio
    async def test_sha_mode_validates_sha_hex(self) -> None:
        """SHA mode rejects non-hex sha."""
        mock_gh = MagicMock()

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="Invalid sha"):
                await fn(_make_request(sha="not-hex!", base_ref="main"))

    @pytest.mark.asyncio
    async def test_sha_mode_validates_base_ref(self) -> None:
        """SHA mode rejects '..' in base_ref."""
        mock_gh = MagicMock()

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="Invalid base_ref"):
                await fn(_make_request(sha="abc1234", base_ref="main/../evil"))


class TestFetchPrDiffErrorCases:
    """Tests for error cases in _fetch_pr_diff_and_description."""

    @pytest.mark.asyncio
    async def test_raises_when_neither_pr_nor_sha(self) -> None:
        """Raises ValueError when neither pr_number nor sha+base_ref provided."""
        mock_gh = MagicMock()

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="must have pr_number or both sha and base_ref"):
                await fn(_make_request())


class TestNodeFetchDiffPreResolvedSha:
    """Tests for _node_fetch_diff using pre_resolved_head_sha from config."""

    @pytest.mark.asyncio
    async def test_node_fetch_diff_uses_pre_resolved_head_sha(self) -> None:
        """_node_fetch_diff passes pre_resolved_head_sha from config to _fetch_pr_diff_and_description."""
        from unittest.mock import AsyncMock, patch

        import importlib
        import sys

        mod = "argus.graph"
        if mod in sys.modules:
            importlib.reload(sys.modules[mod])
        from argus.graph import _node_fetch_diff

        pre_resolved_sha = "aabbccdd" * 5  # 40 hex chars

        config = {"configurable": {"head_sha": pre_resolved_sha}}
        state = {
            "request": _make_request(pr_number=42).model_dump(),
        }

        with (
            patch(
                "argus.graph._fetch_prior_review",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "argus.graph._fetch_dismissed_findings",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=("diff content", "description", pre_resolved_sha, "main", None),
            ) as mock_fetch,
        ):
            await _node_fetch_diff(state, config)

        mock_fetch.assert_awaited_once()
        _, kwargs = mock_fetch.call_args
        assert kwargs.get("pre_resolved_head_sha") == pre_resolved_sha


class TestFetchFullPrChangedFiles:
    """Tests for _fetch_full_pr_changed_files full-PR path resolution and fallback."""

    @pytest.mark.asyncio
    async def test_round1_calls_compare_files_api(self) -> None:
        """On round 1, queries GitHub API to get the full file list across the PR (avoiding diff truncation)."""
        from argus.graph import _fetch_full_pr_changed_files

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [
                {"filename": ".argus/bench.toml", "status": "added"},
                {"filename": "src/main.py", "status": "added"},
            ],
            False,
        )
        diff = "diff --git a/src/main.py b/src/main.py\n+code\n"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            files, unconfirmed = await _fetch_full_pr_changed_files(
                _make_request(pr_number=42),
                base_branch="main",
                head_sha="head1234",
                round_diff=diff,
                prior_sha=None,
            )

        assert [f["filename"] for f in files] == [".argus/bench.toml", "src/main.py"]
        assert unconfirmed is None
        mock_gh.get_compare_files.assert_called_once_with("org/repo", "main", "head1234")

    @pytest.mark.asyncio
    async def test_round2_calls_compare_files_api(self) -> None:
        """On round 2+ (prior_sha is set), calls gh.get_compare_files with base_branch and head_sha."""
        from argus.graph import _fetch_full_pr_changed_files

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [
                {"filename": ".argus/bench.toml", "status": "modified"},
                {"filename": "src/lib.py", "status": "modified"},
            ],
            False,
        )

        round_diff = "diff --git a/src/lib.py b/src/lib.py\n+lib\n"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            files, unconfirmed = await _fetch_full_pr_changed_files(
                _make_request(pr_number=42),
                base_branch="main",
                head_sha="head1234",
                round_diff=round_diff,
                prior_sha="prior1234",
            )

        assert [f["filename"] for f in files] == [".argus/bench.toml", "src/lib.py"]
        assert unconfirmed is None
        mock_gh.get_compare_files.assert_called_once_with("org/repo", "main", "head1234")

    @pytest.mark.asyncio
    async def test_round2_fails_closed_on_api_error(self, caplog: pytest.LogCaptureFixture) -> None:
        """On API failure, fails CLOSED: logs a WARNING and returns an unconfirmed reason string."""
        import logging
        from argus.graph import _fetch_full_pr_changed_files

        mock_gh = MagicMock()
        mock_gh.get_compare_files.side_effect = RuntimeError("GitHub compare rate-limited")

        round_diff = "diff --git a/src/fallback.py b/src/fallback.py\n+fallback\n"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh), caplog.at_level(logging.WARNING):
            files, unconfirmed = await _fetch_full_pr_changed_files(
                _make_request(pr_number=42),
                base_branch="main",
                head_sha="head1234",
                round_diff=round_diff,
                prior_sha="prior1234",
            )

        assert [f["filename"] for f in files] == ["src/fallback.py"]
        assert unconfirmed is not None
        assert "GitHub API comparison failed" in unconfirmed
        assert any(
            "failing closed to prevent unverified bench configuration changes" in record.message
            for record in caplog.records
        )

    @pytest.mark.asyncio
    async def test_truncated_compare_list_fails_closed(self) -> None:
        """When compare API hits cap and cannot paginate, fails closed with unconfirmed reason."""
        from argus.graph import _fetch_full_pr_changed_files

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [{"filename": f"file_{i}.py", "status": "modified"} for i in range(300)],
            True,  # is_truncated
        )
        # pr_files also truncated
        mock_gh.get_pr_files.return_value = (
            [{"filename": f"file_{i}.py", "status": "modified"} for i in range(3000)],
            True,  # is_truncated
        )

        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            files, unconfirmed = await _fetch_full_pr_changed_files(
                _make_request(pr_number=42),
                base_branch="main",
                head_sha="head1234",
                round_diff="diff",
                prior_sha=None,
            )

        assert len(files) == 3000
        assert unconfirmed is not None
        assert "exceeded maximum file limit" in unconfirmed


class TestNodeFetchDiffBenchConfig:
    """Tests for _node_fetch_diff bench_config_changes state population."""

    @pytest.mark.asyncio
    async def test_node_fetch_diff_detects_bench_file_in_round1(self) -> None:
        from unittest.mock import AsyncMock, patch
        from argus.graph import _node_fetch_diff

        diff = "diff --git a/.argus/bench.toml b/.argus/bench.toml\n+model = 'gemini'\n"
        state = {"request": _make_request(pr_number=42).model_dump()}
        config: dict[str, Any] = {"configurable": {}}

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [{"filename": ".argus/bench.toml", "status": "added", "patch": "+model = 'gemini'\n"}],
            False,
        )

        with (
            patch("argus.graph._fetch_prior_review", new_callable=AsyncMock, return_value=None),
            patch("argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=(diff, "", "head1234", "main", None),
            ),
            patch(_GH_CLIENT_CLASS, return_value=mock_gh),
        ):
            result = await _node_fetch_diff(state, config)

        assert result["bench_config_changes"] == [".argus/bench.toml"]
        assert result["bench_config_unconfirmed"] is None

    @pytest.mark.asyncio
    async def test_node_fetch_diff_clean_when_no_bench_config(self) -> None:
        from unittest.mock import AsyncMock, patch
        from argus.graph import _node_fetch_diff

        diff = "diff --git a/src/app.py b/src/app.py\n+print('hello')\n"
        state = {"request": _make_request(pr_number=42).model_dump()}
        config: dict[str, Any] = {"configurable": {}}

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [{"filename": "src/app.py", "status": "modified", "patch": "+print('hello')\n"}],
            False,
        )

        with (
            patch("argus.graph._fetch_prior_review", new_callable=AsyncMock, return_value=None),
            patch("argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=(diff, "", "head1234", "main", None),
            ),
            patch(_GH_CLIENT_CLASS, return_value=mock_gh),
        ):
            result = await _node_fetch_diff(state, config)

        assert result["bench_config_changes"] == []
        assert result["bench_config_unconfirmed"] is None

    @pytest.mark.asyncio
    async def test_node_fetch_diff_excludes_deleted_bench_config(self) -> None:
        """A PR that deletes an existing .argus/bench.toml does not block."""
        from unittest.mock import AsyncMock, patch
        from argus.graph import _node_fetch_diff

        diff = "diff --git a/.argus/bench.toml b/.argus/bench.toml\ndeleted file mode 100644\n--- a/.argus/bench.toml\n+++ /dev/null\n"
        state = {"request": _make_request(pr_number=42).model_dump()}
        config: dict[str, Any] = {"configurable": {}}

        mock_gh = MagicMock()
        mock_gh.get_compare_files.return_value = (
            [{"filename": ".argus/bench.toml", "status": "removed"}],
            False,
        )

        with (
            patch("argus.graph._fetch_prior_review", new_callable=AsyncMock, return_value=None),
            patch("argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=(diff, "", "head1234", "main", None),
            ),
            patch(_GH_CLIENT_CLASS, return_value=mock_gh),
        ):
            result = await _node_fetch_diff(state, config)

        assert result["bench_config_changes"] == []
        assert result["bench_config_unconfirmed"] is None


class TestPrNumberWithSha:
    """``pr_number`` with ``sha``: the PR is kept for context, the commit decides the diff."""

    PIN = "a" * 40
    COMMIT = "1234567890abcdef1234567890abcdef12345678"
    PR_HEAD = "fedcba0987654321fedcba0987654321fedcba09"

    def _gh(self) -> MagicMock:
        gh = MagicMock()
        gh.get_pull_request.return_value = {
            "base_branch": "main",
            "head_sha": self.PR_HEAD,
            "body": "PR description",
        }
        gh.get_compare_metadata.return_value = {"merge_base_sha": self.PIN}
        gh.get_compare_diff.return_value = "diff of the commit"
        return gh

    @pytest.mark.asyncio
    async def test_the_named_commit_decides_the_diff_and_the_pr_gives_context(self) -> None:
        gh = self._gh()
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            diff, description, head, base, pinned = await fn(
                _make_request(pr_number=42, sha=self.COMMIT)
            )
        assert (diff, description, head, base, pinned) == (
            "diff of the commit",
            "PR description",
            self.COMMIT,
            "main",
            self.PIN,
        )
        gh.get_compare_metadata.assert_called_once_with("org/repo", "main", self.COMMIT)
        gh.get_compare_diff.assert_called_once_with(
            "org/repo", self.PIN, self.COMMIT, max_lines=5000
        )

    @pytest.mark.asyncio
    async def test_an_explicit_base_ref_wins_over_the_prs_base_branch(self) -> None:
        gh = self._gh()
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            *_, base, _pinned = await fn(
                _make_request(pr_number=42, sha=self.COMMIT, base_ref="release/1.x")
            )
        assert base == "release/1.x"
        gh.get_compare_metadata.assert_called_once_with("org/repo", "release/1.x", self.COMMIT)

    @pytest.mark.asyncio
    async def test_a_bad_base_ref_is_refused(self) -> None:
        gh = self._gh()
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="Invalid base_branch"):
                await fn(_make_request(pr_number=42, sha=self.COMMIT, base_ref="a/../b"))

    @pytest.mark.asyncio
    async def test_without_a_sha_the_pr_head_is_still_reviewed(self) -> None:
        gh = self._gh()
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            _, _, head, _, _ = await fn(_make_request(pr_number=42))
        assert head == self.PR_HEAD

    @pytest.mark.asyncio
    async def test_a_truncated_compare_never_borrows_the_prs_current_file_list(self) -> None:
        """The PR's file list is the PR's current head, not the named commit: fail closed."""
        from argus.graph import _fetch_full_pr_changed_files

        gh = MagicMock()
        gh.get_compare_files.return_value = (
            [{"filename": f"f{i}.py", "status": "modified"} for i in range(300)],
            True,
        )
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            files, unconfirmed = await _fetch_full_pr_changed_files(
                _make_request(pr_number=42, sha=self.COMMIT),
                base_branch="main",
                head_sha=self.COMMIT,
                round_diff="diff",
                prior_sha=None,
            )
        gh.get_pr_files.assert_not_called()
        assert len(files) == 300
        assert unconfirmed is not None and "exceeded maximum file limit" in unconfirmed


class TestNamedCommitIsAFreshFirstRound:
    """``pr_number`` with ``sha``: no prior round, no dismissals, no history-rewrite handling."""

    COMMIT = "1234567890abcdef1234567890abcdef12345678"
    LATER = "fedcba0987654321fedcba0987654321fedcba09"

    def _prior_row(self, sha: str) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            id="prior-1",
            sha=sha,
            prior_count=1,
            result_json={"verdict": "BLOCKING", "findings": [{"severity": "BLOCKING"}]},
        )

    async def _run(self, request: ReviewRequest, prior_sha: str, config: dict[str, Any]) -> Any:
        import importlib
        import sys

        if "argus.graph" in sys.modules:
            importlib.reload(sys.modules["argus.graph"])
        from argus.graph import _node_fetch_diff

        backend = MagicMock()
        backend.select_latest_completed_round = AsyncMock(return_value=self._prior_row(prior_sha))
        with (
            patch("argus.graph.get_history_backend", return_value=backend),
            patch(
                "argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]
            ) as dismissed,
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=("diff", "desc", self.COMMIT, "main", None),
            ) as fetch,
        ):
            result = await _node_fetch_diff({"request": request.model_dump()}, config)
        return result, backend, dismissed, fetch

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prior_at", ["later", "same"])
    async def test_a_prior_round_is_never_read_or_used(self, prior_at: str) -> None:
        prior_sha = self.LATER if prior_at == "later" else self.COMMIT
        request = _make_request(pr_number=42, sha=self.COMMIT)
        result, backend, dismissed, fetch = await self._run(
            request, prior_sha, {"configurable": {}}
        )
        backend.select_latest_completed_round.assert_not_called()
        dismissed.assert_not_called()
        assert fetch.call_args.kwargs["prior_sha"] is None
        assert result["prior_review"] == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prior_at", ["later", "same"])
    async def test_without_a_named_commit_the_prior_round_is_still_used(
        self, prior_at: str
    ) -> None:
        """The same prior round, with no commit named, is read and scopes the diff."""
        prior_sha = self.LATER if prior_at == "later" else self.COMMIT
        request = _make_request(pr_number=42)
        result, backend, _, fetch = await self._run(request, prior_sha, {"configurable": {}})
        backend.select_latest_completed_round.assert_awaited_once()
        assert fetch.call_args.kwargs["prior_sha"] == prior_sha
        assert result["prior_review"]["reviewed_sha"] == prior_sha

    @pytest.mark.asyncio
    async def test_a_resolved_head_that_differs_from_the_named_commit_is_refused(self) -> None:
        gh = MagicMock()
        gh.get_pull_request.return_value = {"base_branch": "main", "head_sha": self.LATER}
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            with pytest.raises(ValueError, match="differs from the named commit"):
                await fn(
                    _make_request(pr_number=42, sha=self.COMMIT),
                    pre_resolved_head_sha=self.LATER,
                )

    @pytest.mark.asyncio
    async def test_a_resolved_head_equal_to_the_named_commit_is_fine(self) -> None:
        gh = MagicMock()
        gh.get_pull_request.return_value = {"base_branch": "main", "head_sha": self.LATER}
        gh.get_compare_metadata.return_value = {"merge_base_sha": "a" * 40}
        gh.get_compare_diff.return_value = "d"
        with patch(_GH_CLIENT_CLASS, return_value=gh):
            fn = _reload_graph()
            _, _, head, _, _ = await fn(
                _make_request(pr_number=42, sha=self.COMMIT), pre_resolved_head_sha=self.COMMIT
            )
        assert head == self.COMMIT


class TestPinnedBaseMatchesReceipt:
    """Round-1 and SHA-mode diffs use the merge base pinned once, even if the base branch moves."""

    PIN1, PIN2 = "a" * 40, "b" * 40

    @pytest.mark.asyncio
    async def test_pr_mode_diff_uses_pinned_base_once(self) -> None:
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {"base_branch": "main", "head_sha": "abc123def456"}
        mock_gh.get_compare_metadata.side_effect = [
            {"merge_base_sha": self.PIN1},
            {"merge_base_sha": self.PIN2},  # base moved: a second pin would differ
        ]
        mock_gh.get_compare_diff.return_value = "d"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            *_, pinned = await fn(_make_request(pr_number=42))
        assert pinned == self.PIN1
        assert mock_gh.get_compare_metadata.call_count == 1
        mock_gh.get_compare_diff.assert_called_once_with(
            "org/repo", self.PIN1, "abc123def456", max_lines=5000
        )

    @pytest.mark.asyncio
    async def test_sha_mode_diff_uses_pinned_base(self) -> None:
        mock_gh = MagicMock()
        mock_gh.get_compare_metadata.return_value = {"merge_base_sha": self.PIN1}
        mock_gh.get_compare_diff.return_value = "d"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            *_, pinned = await fn(_make_request(sha="abc123def456", base_ref="main"))
        assert pinned == self.PIN1
        mock_gh.get_compare_diff.assert_called_once_with(
            "org/repo", self.PIN1, "abc123def456", max_lines=5000
        )

    @pytest.mark.asyncio
    async def test_pin_failure_returns_none(self) -> None:
        mock_gh = MagicMock()
        mock_gh.get_pull_request.return_value = {"base_branch": "main", "head_sha": "abc123def456"}
        mock_gh.get_compare_metadata.side_effect = RuntimeError("boom")
        mock_gh.get_compare_diff.return_value = "d"
        with patch(_GH_CLIENT_CLASS, return_value=mock_gh):
            fn = _reload_graph()
            *_, pinned = await fn(_make_request(pr_number=42))
        assert pinned is None  # scope gate halts on None

    @pytest.mark.asyncio
    async def test_node_passes_same_pinned_base_to_bench_guard(self) -> None:
        from argus.graph import _node_fetch_diff

        pin = self.PIN1
        state = {"request": _make_request(pr_number=42).model_dump()}
        with (
            patch("argus.graph._fetch_prior_review", new_callable=AsyncMock, return_value=None),
            patch("argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=("d", "", "head1234", "main", pin),
            ),
            patch("argus.graph._pin_scope_base") as node_pin,
            patch(
                "argus.graph._fetch_full_pr_changed_files",
                new_callable=AsyncMock,
                return_value=([], None),
            ) as full,
        ):
            result = await _node_fetch_diff(state, {"configurable": {}})
        node_pin.assert_not_called()
        assert full.call_args.kwargs["base_sha"] == pin
        assert result["scope_base_sha"] == pin

    @pytest.mark.asyncio
    @pytest.mark.parametrize("old_verdict", ["APPROVE", "BLOCKING"])
    async def test_new_attempt_clears_checkpointed_terminal_decisions(
        self, old_verdict: str
    ) -> None:
        from argus.graph import _node_fetch_diff

        state = {
            "request": _make_request(pr_number=42).model_dump(),
            "response": {"verdict": old_verdict},
            "scope": {"head_sha": "previous-head"},
        }
        with (
            patch("argus.graph._fetch_prior_review", new_callable=AsyncMock, return_value=None),
            patch("argus.graph._fetch_dismissed_findings", new_callable=AsyncMock, return_value=[]),
            patch(
                "argus.graph._fetch_pr_diff_and_description",
                new_callable=AsyncMock,
                return_value=("d", "", "a" * 40, "main", self.PIN1),
            ),
            patch(
                "argus.graph._fetch_full_pr_changed_files",
                new_callable=AsyncMock,
                return_value=([], None),
            ),
        ):
            result = await _node_fetch_diff(state, {"configurable": {}})
        assert result.get("response") == {}
        assert result.get("scope") == {}
