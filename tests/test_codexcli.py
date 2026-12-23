"""Finding the installed Codex CLI and mounting it into the sandbox."""
import json
import os
import subprocess

import pytest

from summarizer import codexcli, config, summarize


@pytest.fixture
def user_codex(tmp_path, monkeypatch):
    """An npm-style Codex in a user's prefix, first on PATH; returns its package folder."""
    package = tmp_path / "prefix/lib/node_modules/@openai/codex"
    (package / "bin").mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({"name": "@openai/codex"}))
    script = package / "bin/codex.js"
    script.write_text("#!/bin/sh\necho \"codex ran: $0\"\ntouch /opt/codex/x 2>/dev/null || echo read-only\n")
    script.chmod(0o755)
    (tmp_path / "prefix/bin").mkdir()
    (tmp_path / "prefix/bin/codex").symlink_to("../lib/node_modules/@openai/codex/bin/codex.js")
    monkeypatch.setenv("PATH", f"{tmp_path / 'prefix/bin'}:{os.environ['PATH']}")
    return package


@pytest.mark.real_codex_lookup
def test_a_user_install_is_mounted_alone_and_read_only(user_codex, tmp_path):
    args = codexcli.sandbox_args()
    binds = [args[i + 1:i + 3] for i, a in enumerate(args) if "bind" in a]
    assert args[0] == "--ro-bind" and binds == [[str(user_codex), "/opt/codex"]]
    assert args[-1] == "/opt/codex-bin:/usr/local/bin:/usr/bin"


@pytest.mark.real_codex_lookup
def test_a_user_install_starts_in_the_real_sandbox(user_codex, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "NETJAIL", False)
    for name in ("in", "out"):
        (tmp_path / name).mkdir()
    cmd = [a for a in summarize._bwrap(tmp_path) if a != "--share-net"]  # tests stay offline
    p = subprocess.run([*cmd, "codex"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "codex ran: /opt/codex-bin/codex" in p.stdout and "read-only" in p.stdout
    hidden = subprocess.run([*cmd, "ls", str(user_codex), "/home"], capture_output=True, text=True)
    assert hidden.returncode != 0 and not hidden.stdout


@pytest.mark.real_codex_lookup
def test_a_global_install_needs_no_mount(monkeypatch):
    monkeypatch.setattr(codexcli.shutil, "which", lambda name: "/usr/bin/env")
    assert codexcli.sandbox_args() == ["--setenv", "PATH", "/usr/local/bin:/usr/bin"]


@pytest.mark.real_codex_lookup
def test_a_missing_or_foreign_codex_is_a_clear_admin_error(user_codex, tmp_path, monkeypatch):
    (user_codex / "package.json").write_text(json.dumps({"name": "something-else"}))
    with pytest.raises(summarize.SummaryError) as e:
        summarize._bwrap(tmp_path)
    assert str(e.value) == summarize.AI_FAILED and "npm package" in e.value.detail
    monkeypatch.setattr(codexcli.shutil, "which", lambda name: None)
    with pytest.raises(summarize.SummaryError) as e:
        summarize._bwrap(tmp_path)
    assert "isn't installed" in e.value.detail


def test_update_command_uses_sudo_only_when_needed(user_codex, monkeypatch):
    assert codexcli.update_command() == "npm install -g @openai/codex"
    monkeypatch.setattr(codexcli.os, "access", lambda path, mode: False)
    assert codexcli.update_command() == "sudo npm install -g @openai/codex"
