
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from titan.sandbox.bwrap import BubblewrapSandbox


def main():
    if not sys.platform.startswith("linux"):
        print("Bubblewrap sandbox checks require Linux; skipped.")
        return

    with TemporaryDirectory() as temp_dir:
        project = Path(temp_dir)

        sandbox = BubblewrapSandbox(project)

        # 1. Check the working directory.
        result = sandbox.run(["/usr/bin/pwd"])
        print("PWD:", result.stdout.strip())
        assert result.stdout.strip() == "/workspace"

        # 2. Check project write access.
        result = sandbox.run([
            "/usr/bin/touch",
            "/workspace/sandbox-test.txt",
        ])
        assert result.returncode == 0
        assert (project / "sandbox-test.txt").exists()

        # 3. Check that system directories are read-only.
        result = sandbox.run([
            "/usr/bin/touch",
            "/etc/sandbox-test.txt",
        ])
        assert result.returncode != 0

        # 4. Check that other host paths are unavailable.
        result = sandbox.run([
            "/usr/bin/ls",
            "/mnt/c",
        ])
        assert result.returncode != 0

        # 5. Check temporary storage.
        result = sandbox.run([
            "/usr/bin/touch",
            "/tmp/sandbox-temp.txt",
        ])
        assert result.returncode == 0

        print("All sandbox checks passed.")


if __name__ == "__main__":
    main()
