import json
from typing import Any
from pathlib import Path


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json_file(path: Path, data: Any, indent: int = 2) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=indent, ensure_ascii=False)


def list_json_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    
    return sorted(path for path in directory.glob("*.json") if path.is_file())
