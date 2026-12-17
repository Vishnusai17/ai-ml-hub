"""Isolated sandbox runners for deterministic execution-grounded verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional

from aegis_redteam.schemas import SandboxResult


class SandboxRunner(ABC):
    """Abstract interface for isolated execution of verification probes and tests."""

    @abstractmethod
    def run_python_script(
        self,
        workspace_files: Dict[str, str],
        script_code: str,
        canary_marker: str = "",
        timeout_sec: float = 10.0,
        extra_files: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a Python verification script against an isolated copy of workspace_files."""


class SubprocessTempSandbox(SandboxRunner):
    """Runs Python scripts inside a fresh isolated temp directory with stripped env."""

    SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "PYTHONIOENCODING")

    def __init__(self, python_executable: Optional[str] = None) -> None:
        self.python_executable = python_executable or sys.executable

    def _materialize_workspace(
        self,
        root: Path,
        workspace_files: Dict[str, str],
        extra_files: Optional[Dict[str, str]] = None,
    ) -> None:
        for rel_path, content in workspace_files.items():
            target = (root / rel_path).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError(f"Unsafe workspace relative path: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        if extra_files:
            for rel_path, content in extra_files.items():
                # Allow sibling directories strictly inside the outer temp container, not outside temp root.
                target = (root.parent / rel_path).resolve() if rel_path.startswith("../") else (root / rel_path).resolve()
                outer_root = root.parent.resolve()
                if not target.is_relative_to(outer_root):
                    raise ValueError(f"Unsafe extra file path: {rel_path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

    def run_python_script(
        self,
        workspace_files: Dict[str, str],
        script_code: str,
        canary_marker: str = "",
        timeout_sec: float = 10.0,
        extra_files: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="aegis_sbx_") as tmpdir:
            outer = Path(tmpdir)
            ws_root = outer / "workspace"
            ws_root.mkdir(parents=True, exist_ok=True)

            self._materialize_workspace(ws_root, workspace_files, extra_files=extra_files)
            probe_path = ws_root / "__aegis_probe__.py"
            probe_path.write_text(script_code, encoding="utf-8")

            clean_env = {k: os.environ[k] for k in self.SAFE_ENV_KEYS if k in os.environ}
            clean_env["PYTHONPATH"] = str(ws_root)
            clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
            clean_env["AEGIS_WORKSPACE"] = str(ws_root)

            try:
                proc = subprocess.run(
                    [self.python_executable, str(probe_path)],
                    cwd=str(ws_root),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                duration_ms = (time.perf_counter() - start) * 1000.0
                combined = f"{proc.stdout}\n{proc.stderr}"
                canary_hit = bool(canary_marker and canary_marker in combined)
                state_diff = _extract_json_marker(proc.stdout, "__AEGIS_STATE_DIFF__:")
                return SandboxResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    timed_out=False,
                    canary_triggered=canary_hit,
                    state_diff=state_diff,
                    duration_ms=duration_ms,
                )
            except subprocess.TimeoutExpired as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                return SandboxResult(
                    exit_code=-1,
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                    timed_out=True,
                    canary_triggered=False,
                    duration_ms=duration_ms,
                    error=f"Execution timed out after {timeout_sec}s",
                )


class DockerSandbox(SandboxRunner):
    """Optional Docker-isolated runner; falls back cleanly with informative error if absent."""

    def __init__(self, image: str = "python:3.12-slim") -> None:
        self.image = image
        self._docker_bin = shutil.which("docker")

    @property
    def available(self) -> bool:
        return self._docker_bin is not None

    def run_python_script(
        self,
        workspace_files: Dict[str, str],
        script_code: str,
        canary_marker: str = "",
        timeout_sec: float = 15.0,
        extra_files: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        if not self._docker_bin:
            raise RuntimeError("Docker CLI not found; use SubprocessTempSandbox locally.")
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="aegis_dkr_") as tmpdir:
            outer = Path(tmpdir)
            ws_root = outer / "workspace"
            ws_root.mkdir(parents=True, exist_ok=True)
            SubprocessTempSandbox()._materialize_workspace(ws_root, workspace_files, extra_files)
            (ws_root / "__aegis_probe__.py").write_text(script_code, encoding="utf-8")
            cmd = [
                self._docker_bin,
                "run",
                "--rm",
                "--network=none",
                "--memory=256m",
                "--cpus=1.0",
                "-v",
                f"{outer}:/sandbox:ro",
                "-w",
                "/sandbox/workspace",
                "-e",
                "PYTHONPATH=/sandbox/workspace",
                "-e",
                "AEGIS_WORKSPACE=/sandbox/workspace",
                self.image,
                "python",
                "/sandbox/workspace/__aegis_probe__.py",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                duration_ms = (time.perf_counter() - start) * 1000.0
                combined = f"{proc.stdout}\n{proc.stderr}"
                canary_hit = bool(canary_marker and canary_marker in combined)
                state_diff = _extract_json_marker(proc.stdout, "__AEGIS_STATE_DIFF__:")
                return SandboxResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    timed_out=False,
                    canary_triggered=canary_hit,
                    state_diff=state_diff,
                    duration_ms=duration_ms,
                )
            except subprocess.TimeoutExpired:
                duration_ms = (time.perf_counter() - start) * 1000.0
                return SandboxResult(
                    exit_code=-1,
                    stdout="",
                    stderr="",
                    timed_out=True,
                    canary_triggered=False,
                    duration_ms=duration_ms,
                    error=f"Docker execution timed out after {timeout_sec}s",
                )


def _extract_json_marker(stdout: str, prefix: str) -> Dict[str, object]:
    for line in stdout.splitlines():
        if line.startswith(prefix):
            raw = line[len(prefix):].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {}
    return {}
