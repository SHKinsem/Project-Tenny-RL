"""Collect the registry, shared runtime and every registered module for release."""

from pathlib import Path

from .registry import _read_document, _registered_ids, parse_policy


def release_files(root=None):
    """Return package-relative paths and their source files without importing policy code."""
    source = Path(root) if root is not None else Path(__file__).parent
    source = source.resolve(strict=True)

    def checked(path):
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(source):
            raise ValueError(f"Policy release path escapes the package: {path.name}")
        return path

    registry_file = checked(source / "registry.json")
    modules = _registered_ids(source)
    files = [registry_file, *sorted(source.glob("*.py"))]
    if (source / "README.md").is_file():
        files.append(source / "README.md")
    for name in (*modules, "_template"):
        directory = checked(source / name)
        descriptor = checked(directory / "policy.json")
        parse_policy(_read_document(descriptor), expected_id=None if name == "_template" else name)
        for path in sorted(directory.rglob("*")):
            if "__pycache__" in path.relative_to(directory).parts:
                continue
            if checked(path).is_file() and path.suffix != ".pyc":
                files.append(path)

    return {f"policy_modules/{path.relative_to(source).as_posix()}": checked(path) for path in files}
