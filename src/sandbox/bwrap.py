
import shutil
import subprocess
from pathlib import Path


class SandboxError(RuntimeError):
    pass


class BubblewrapSandbox:
    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root).resolve(strict=True)

        if not self.project_root.is_dir():
            raise SandboxError("Project root must be a directory.")

        self.bwrap = shutil.which("bwrap")

        if not self.bwrap:
            raise SandboxError(
                "Bubblewrap is not installed or is not available on PATH."
            )

    def build_command(self, command: list[str]) -> list[str]:
        if not command:
            raise SandboxError("No command was provided.")

        return [
            self.bwrap,

            # Process lifecycle
            "--die-with-parent",
            "--new-session",

            # Namespace isolation
            "--unshare-user",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-net",

            # Read-only system filesystem
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/etc", "/etc",

            # Standard Ubuntu filesystem symlinks
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",

            # Isolated process and device filesystems
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",

            # Project workspace
            "--dir", "/workspace",
            "--bind", str(self.project_root), "/workspace",
            "--chdir", "/workspace",

            # Controlled environment
            "--clearenv",
            "--setenv", "HOME", "/tmp",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "UV_CACHE_DIR", "/tmp/uv-cache",
            "--setenv", "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8",

            # Execute the requested command
            "--",
            *command,
        ]

    def run(
        self,
        command: list[str],
        timeout: int = 120,
    ) -> subprocess.CompletedProcess:
        sandbox_command = self.build_command(command)

        try:
            return subprocess.run(
                sandbox_command,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(
                f"Command exceeded the {timeout}-second timeout."
            ) from exc
        except OSError as exc:
            raise SandboxError(
                f"Could not start the sandbox: {exc}"
            ) from exc
