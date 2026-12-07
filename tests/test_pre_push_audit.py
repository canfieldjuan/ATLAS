from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ascii_python_policy_fails_when_interpreter_missing() -> None:
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "extracted" / "_shared" / "scripts" / "check_ascii_python.sh"),
            "extracted_content_pipeline",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": "/definitely/missing/python"},
    )

    assert result.returncode == 1
    assert "could not enumerate extracted_content_pipeline Python files" in result.stderr
    assert "ASCII check passed" not in result.stdout


def test_pre_push_audit_runs_plan_auditors_for_touched_plan(tmp_path):
    repo = tmp_path / "repo"
    _write_fixture_repo(repo)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    plan = repo / "plans" / "PR-Wrapper-Smoke.md"
    plan.parent.mkdir()
    (repo / "scripts" / "wrapper_smoke.py").write_text("print('ok')\n", encoding="utf-8")
    plan.write_text(_plan_text(total_loc=39), encoding="utf-8")
    _git(repo, "add", "plans/PR-Wrapper-Smoke.md", "scripts/wrapper_smoke.py")
    _git(repo, "commit", "-m", "add wrapper smoke")

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "pre_push_audit.sh")],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Plan shape: plans/PR-Wrapper-Smoke.md" in result.stdout
    assert "Plan admission" in result.stdout
    assert "PR-side docs/test consistency" in result.stdout
    assert "required branch-added plan: plans/PR-Wrapper-Smoke.md" in result.stdout
    assert "Plan files touched: plans/PR-Wrapper-Smoke.md" in result.stdout
    assert "Plan diff size: plans/PR-Wrapper-Smoke.md" in result.stdout
    assert "all checks passed" in result.stdout


def test_pre_push_audit_rejects_planless_non_markdown_diff(tmp_path):
    repo = tmp_path / "repo"
    _write_fixture_repo(repo)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    (repo / "scripts" / "wrapper_smoke.py").write_text("print('changed')\n", encoding="utf-8")
    _git(repo, "add", "scripts/wrapper_smoke.py")
    _git(repo, "commit", "-m", "unplanned code change")

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "pre_push_audit.sh")],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )

    assert result.returncode == 1
    assert "Plan admission" in result.stdout
    assert "must add exactly one" in result.stdout


def test_pre_push_audit_explicitly_allows_markdown_only_diff(tmp_path):
    repo = tmp_path / "repo"
    _write_fixture_repo(repo)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs" / "example.md").write_text("# docs only\n", encoding="utf-8")
    _git(repo, "add", "docs/example.md")
    _git(repo, "commit", "-m", "docs change")

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "pre_push_audit.sh")],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Markdown-only diff is explicitly exempt" in result.stdout


def test_pre_push_audit_ignores_deleted_working_tree_plan(tmp_path):
    repo = tmp_path / "repo"
    _write_fixture_repo(repo)
    plan = repo / "plans" / "PR-Deleted-Smoke.md"
    plan.parent.mkdir()
    plan.write_text(_plan_text(total_loc=38), encoding="utf-8")
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    plan.unlink()

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "pre_push_audit.sh")],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Plan shape: plans/PR-Deleted-Smoke.md" not in result.stdout
    assert "all checks passed" in result.stdout


def test_pre_push_audit_runs_shape_only_for_locally_modified_committed_plan(tmp_path):
    repo = tmp_path / "repo"
    _write_fixture_repo(repo)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    plan = repo / "plans" / "PR-Wrapper-Smoke.md"
    plan.parent.mkdir()
    (repo / "scripts" / "wrapper_smoke.py").write_text("print('ok')\n", encoding="utf-8")
    plan.write_text(_plan_text(total_loc=39), encoding="utf-8")
    _git(repo, "add", "plans/PR-Wrapper-Smoke.md", "scripts/wrapper_smoke.py")
    _git(repo, "commit", "-m", "add wrapper smoke")
    plan.write_text(_plan_text(total_loc=999), encoding="utf-8")

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "pre_push_audit.sh")],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Plan shape: plans/PR-Wrapper-Smoke.md" in result.stdout
    assert "Plan files touched: plans/PR-Wrapper-Smoke.md" not in result.stdout
    assert "Plan diff size: plans/PR-Wrapper-Smoke.md" not in result.stdout
    assert "all checks passed" in result.stdout


def _write_fixture_repo(repo: Path) -> None:
    (repo / "scripts").mkdir(parents=True)
    for name in (
        "_audit_repo_root.py",
        "_mcp_tool_registrations.py",
        "_pr_change_policy.py",
        "audit_claude_md_claims.py",
        "audit_extracted_manifests.py",
        "audit_mcp_port_assignments.py",
        "audit_mcp_tool_names_match_docs.py",
        "audit_plan_doc.py",
        "audit_plan_doc_files_touched.py",
        "audit_plan_doc_diff_size.py",
        "audit_pr_side_docs_test_consistency.py",
        "audit_pr_plan_presence.py",
        "audit_pr_watcher_safety.py",
        "audit_ui_test_enrollment.py",
        "check_required_status_checks.py",
        "pre_push_audit.sh",
    ):
        (repo / "scripts" / name).write_text(
            (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    _write_claude_md(repo / "CLAUDE.md")
    _write_config(repo / "atlas_brain" / "config.py")
    _write_mcp_servers(repo / "atlas_brain" / "mcp")
    _write_manifest(repo / "extracted_fixture" / "manifest.json")
    _write_pr_side_consistency_fixture(repo)


def _write_pr_side_consistency_fixture(repo: Path) -> None:
    (repo / "ci").mkdir(parents=True)
    (repo / "docs").mkdir(exist_ok=True)
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "ci" / "gates.yml").write_text(
        """gates:
  - id: live-reconciliation
    name: AI reconciliation live
    context: live-reconciliation
    enforcement: branch_required
    trusted_base: true
    workflow: .github/workflows/ai_reconciliation_live.yml
    local_command: null
""",
        encoding="utf-8",
    )
    (repo / ".github" / "workflows" / "ai_reconciliation_live.yml").write_text(
        "name: AI Reconciliation Live fixture\n",
        encoding="utf-8",
    )
    (repo / "docs" / "SECURITY_GUARDRAILS.md").write_text(
        """# Security Guardrails

Target branch protection for `main` is derived from `ci/gates.yml` entries
marked `branch_required`: `live-reconciliation`, all pinned to the GitHub
Actions app source.
""",
        encoding="utf-8",
    )
    (repo / ".github" / "workflows" / "branch_protection_required_checks.yml").write_text(
        """on:
  push:
    branches:
      - main
    paths:
      - ".github/workflows/ai_reconciliation_live.yml"
      - ".github/workflows/branch_protection_required_checks.yml"
      - "ci/gates.yml"
      - "docs/SECURITY_GUARDRAILS.md"
      - "scripts/check_required_status_checks.py"
      - "tests/test_security_guardrails_workflow.py"
""",
        encoding="utf-8",
    )
    (repo / "tests" / "test_security_guardrails_workflow.py").write_text(
        """REQUIRED_STATUS_CONTEXTS = ("live-reconciliation",)
REQUIRED_STATUS_WORKFLOW_PATHS = (
    ".github/workflows/ai_reconciliation_live.yml",
    "ci/gates.yml",
)
""",
        encoding="utf-8",
    )


def _write_claude_md(path: Path) -> None:
    text = """# Fixture

ATLAS_MCP_CRM_PORT=8056
ATLAS_MCP_EMAIL_PORT=8057
ATLAS_MCP_TWILIO_PORT=8058
ATLAS_MCP_CALENDAR_PORT=8059
ATLAS_MCP_INVOICING_PORT=8060
ATLAS_MCP_INVOICING_READONLY_PORT=8065
ATLAS_MCP_CONTENT_OPS_DEFLECTION_READONLY_PORT=8067
ATLAS_MCP_CONTENT_OPS_MARKETER_VERIFY_PORT=8068
ATLAS_MCP_INTELLIGENCE_PORT=8061
ATLAS_MCP_B2B_CHURN_PORT=8062

### CRM MCP Server (15 tools)
# SSE HTTP mode (port 8056)
python -m atlas_brain.mcp.crm_server --sse
{crm_tools}
### Email MCP Server (9 tools)
# SSE HTTP mode (port 8057)
python -m atlas_brain.mcp.email_server --sse
{email_tools}
### Twilio MCP Server (10 tools)
# SSE HTTP mode (port 8058)
python -m atlas_brain.mcp.twilio_server --sse
{twilio_tools}
### Calendar MCP Server (8 tools)
# SSE HTTP mode (port 8059)
python -m atlas_brain.mcp.calendar_server --sse
{calendar_tools}
### Invoicing MCP Server (18 tools)
# SSE HTTP mode (port 8060)
python -m atlas_brain.mcp.invoicing_server --sse
{invoicing_tools}
### Invoicing Readonly MCP Server (8 tools)
# SSE HTTP mode (port 8065)
python -m atlas_brain.mcp.invoicing_readonly_server --sse
{invoicing_readonly_tools}
### Content Ops Deflection Readonly MCP Server (3 tools)
# SSE HTTP mode (port 8067)
python -m atlas_brain.mcp.content_ops_deflection_readonly_server --sse
{content_ops_deflection_readonly_tools}
### Content Ops Marketer Verify MCP Server (1 tools)
# SSE HTTP mode (port 8068)
python -m atlas_brain.mcp.content_ops_marketer_verify_server --sse
{content_ops_marketer_verify_tools}
### Intelligence MCP Server (33 tools)
# SSE HTTP mode (port 8061)
python -m atlas_brain.mcp.intelligence_server --sse
{intelligence_tools}
### B2B Churn Intelligence MCP Server (83 tools)
# SSE HTTP mode (port 8062)
python -m atlas_brain.mcp.b2b_churn_server --sse
{b2b_tools}
### Universal Scraper MCP Server (5 tools)
# SSE HTTP mode (port 8063)
python -m atlas_brain.mcp.scraper_server --sse
{scraper_tools}
### Memory MCP Server (15 tools)
# SSE HTTP mode (port 8064)
python -m atlas_brain.mcp.memory_server --sse
{memory_tools}
""".format(
        crm_tools=_tool_list(15),
        email_tools=_tool_list(9),
        twilio_tools=_tool_list(10),
        calendar_tools=_tool_list(8),
        invoicing_tools=_tool_list(18),
        invoicing_readonly_tools=_tool_list(8),
        content_ops_deflection_readonly_tools=_tool_list(3),
        content_ops_marketer_verify_tools=_tool_list(1),
        intelligence_tools=_tool_list(33),
        b2b_tools=_tool_list(83),
        scraper_tools=_tool_list(5),
        memory_tools=_tool_list(15),
    )
    path.write_text(text, encoding="utf-8")


def _write_config(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        """from pydantic import Field

class MCPConfig:
    crm_port: int = Field(default=8056)
    email_port: int = Field(default=8057)
    twilio_port: int = Field(default=8058)
    calendar_port: int = Field(default=8059)
    invoicing_port: int = Field(default=8060)
    invoicing_readonly_port: int = Field(default=8065)
    content_ops_deflection_readonly_port: int = Field(default=8067)
    content_ops_marketer_verify_port: int = Field(default=8068)
    intelligence_port: int = Field(default=8061)
    b2b_churn_port: int = Field(default=8062)
    scraper_port: int = Field(default=8063)
    memory_port: int = Field(default=8064)
""",
        encoding="utf-8",
    )


def _write_mcp_servers(mcp_dir: Path) -> None:
    mcp_dir.mkdir(parents=True)
    counts = {
        "crm_server.py": 15,
        "email_server.py": 9,
        "twilio_server.py": 10,
        "calendar_server.py": 8,
        "invoicing_server.py": 18,
        "invoicing_readonly_server.py": 8,
        "content_ops_deflection_readonly_server.py": 3,
        "content_ops_marketer_verify_server.py": 1,
        "intelligence_server.py": 33,
        "scraper_server.py": 5,
        "memory_server.py": 15,
    }
    for filename, count in counts.items():
        (mcp_dir / filename).write_text(_decorators(count), encoding="utf-8")
    (mcp_dir / "b2b").mkdir()
    (mcp_dir / "b2b" / "fixture.py").write_text(_decorators(83), encoding="utf-8")


def _write_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text('{"mappings": [], "owned": []}\n', encoding="utf-8")


def _decorators(count: int) -> str:
    return "\n".join("@mcp.tool\ndef tool_%s():\n    pass\n" % idx for idx in range(count))


def _tool_list(count: int) -> str:
    return ", ".join(f"`tool_{idx}`" for idx in range(count))


def _plan_text(*, total_loc: int) -> str:
    return """# PR-Wrapper-Smoke

## Why this slice exists

Test fixture.

### Problem-derived contract

- Root cause: fixture.
- Correct fix must touch/change: fixture.
- Must not change: fixture.

## Scope (this PR)

Ownership lane: dev-workflow/fixture
Slice phase: Workflow/process

### Review Contract

- Acceptance criteria: fixture.
- Reachability proof: N/A -- fixture only.
- Affected surfaces: fixture.
- Risk areas: fixture.
- Reviewer rules triggered: R2, R10.

### Files touched

- `plans/PR-Wrapper-Smoke.md`
- `scripts/wrapper_smoke.py`

## Mechanism

Test fixture.

## Intentional

Test fixture.

## Deferred

None.

## Verification

```bash
bash scripts/pre_push_audit.sh
```

## Estimated diff size

| File | LOC |
|---|---:|
| `plans/PR-Wrapper-Smoke.md` | 38 |
| `scripts/wrapper_smoke.py` | 1 |
| **Total** | **~%d** |
""" % total_loc


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
