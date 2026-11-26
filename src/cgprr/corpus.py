from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Doc:
    doc_id: str; title: str; doc_type: str; college: str; state: str; quota: str; session: str; text: str; status: str

def load_docs(path: str | Path) -> list[Doc]:
    with Path(path).open(encoding="utf-8") as f:
        return [Doc(**{k:r.get(k,"") for k in Doc.__dataclass_fields__}) for r in map(json.loads,f)]
