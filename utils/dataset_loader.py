from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def load_jsonl(file_path: str | Path, schema: type[T]) -> list[T]:
    path = Path(file_path)
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = schema.model_validate_json(line)
                records.append(record)

            except ValidationError as exc:
                raise ValueError(
                    f"Validation failed in {path}, "
                    f"line {line_number}: {exc}"
                ) from exc

    if not records:
        raise ValueError(f"Dataset is empty: {path}")

    return records