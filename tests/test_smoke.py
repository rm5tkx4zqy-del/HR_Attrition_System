from pathlib import Path
import ast


def test_project_entrypoints_are_valid_python():
    project_root = Path(__file__).resolve().parents[1]
    for relative_path in ["main.py", "app.py"]:
        source = (project_root / relative_path).read_text(encoding="utf-8")
        ast.parse(source)


def test_main_module_contains_entrypoint():
    project_root = Path(__file__).resolve().parents[1]
    source = (project_root / "main.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert "main()" in source
