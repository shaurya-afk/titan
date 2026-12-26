from pathlib import Path
from tempfile import TemporaryDirectory

from titan.tools.registry import build_tools


def main():
    with TemporaryDirectory() as temp_dir:
        project = Path(temp_dir)
        (project / "app.py").write_text("print('one')\nprint('two')\n")
        (project / ".env").write_text("SECRET=do-not-read\n")

        tools = {t.name: t for t in build_tools(project)}

        assert "app.py" in tools["get_project_map"].invoke({})
        assert "app.py" in tools["list_files"].invoke({})

        output = tools["read_file"].invoke({"path": "app.py", "max_lines": 1})
        assert "1: print('one')" in output and "two" not in output

        for blocked in (".env", "../outside.py", "/etc/hostname"):
            result = tools["read_file"].invoke({"path": blocked})
            assert "do-not-read" not in result
            assert "1: " not in result, f"{blocked} was readable"

        print("All tool checks passed.")


if __name__ == "__main__":
    main()
