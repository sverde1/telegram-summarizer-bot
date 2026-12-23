"""Where the Codex CLI is installed: globally (/usr) or in the user's own npm prefix (e.g. ~/.local)."""
import json
import os
import shutil
from pathlib import Path

NPM_PACKAGE = "@openai/codex"
# Where a Codex from outside /usr appears in the sandbox. Fixed paths, so nothing inside shows the home dir.
_MOUNT = "/opt/codex"
_BIN = "/opt/codex-bin"
_SYSTEM_PATH = "/usr/local/bin:/usr/bin"


class NotFound(Exception):
    """Codex isn't installed, or not in a way the sandbox can mount (the message is for admins)."""


def _executable() -> Path | None:
    """The real file behind the `codex` command on PATH (npm links it into its bin dir); None without one."""
    found = shutil.which("codex")
    return Path(found).resolve() if found else None


def _package(exe: Path) -> Path | None:
    """The npm package folder `exe` belongs to, or None if it isn't part of Codex's npm package.

    The name in package.json is checked because this folder gets mounted into the sandbox: a stray link must
    never expose some other folder.
    """
    for folder in exe.parents:
        try:
            manifest = json.loads((folder / "package.json").read_text())
        except (OSError, ValueError):
            continue
        # The nearest package.json decides; looking further up could only find a folder around the package.
        return folder if isinstance(manifest, dict) and manifest.get("name") == NPM_PACKAGE else None
    return None


def sandbox_args() -> list[str]:
    """bwrap arguments that make the `codex` command work in a sandbox that already mounts /usr.

    Looked up on every call, so moving or updating Codex needs no bot restart.

    Returns:
        PATH, plus for a Codex outside /usr a read-only mount of its npm package folder alone.

    Raises:
        NotFound: There is no Codex on PATH, or it's outside /usr and not npm's.
    """
    exe = _executable()
    if exe is None:
        raise NotFound(f"Codex isn't installed (no `codex` on the bot's PATH). Run: npm install -g {NPM_PACKAGE}")
    if exe.is_relative_to("/usr"):
        return ["--setenv", "PATH", _SYSTEM_PATH]
    package = _package(exe)
    if package is None:
        raise NotFound(f"{exe} isn't Codex's npm package, so the sandbox can't use it. "
                       f"Run: npm install -g {NPM_PACKAGE}")
    return ["--ro-bind", str(package), _MOUNT,
            "--symlink", f"{_MOUNT}/{exe.relative_to(package)}", f"{_BIN}/codex",
            "--setenv", "PATH", f"{_BIN}:{_SYSTEM_PATH}"]


def update_command() -> str:
    """The command that updates the installed Codex: with sudo unless this user can write to its folder."""
    exe = _executable()
    package = _package(exe) if exe else None
    # npm replaces the package folder, so what counts is write access to the folder around it.
    own = package is not None and os.access(package.parent, os.W_OK)
    return f"{'' if own else 'sudo '}npm install -g {NPM_PACKAGE}"
