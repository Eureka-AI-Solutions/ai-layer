"""judge contract and verdict cache"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

# bump when a rubric's meaning changes but its text doesn't
RUBRIC_VERSION = "1.0.0"


@dataclass(frozen=True)
class JudgeContract:
    model: str
    rubric_version: str
    prompt_hash: str

    @property
    def key(self) -> str:
        return f"{self.model}|{self.rubric_version}|{self.prompt_hash}"

    def as_dict(self) -> dict:
        return {
            "judge_model": self.model,
            "rubric_version": self.rubric_version,
            "prompt_hash": self.prompt_hash,
        }


def build_contract(model: str, prompts: dict[str, str]) -> JudgeContract:
    digest = hashlib.sha256()
    for name in sorted(prompts):
        digest.update(name.encode())
        digest.update(prompts[name].encode())
    return JudgeContract(
        model=model,
        rubric_version=RUBRIC_VERSION,
        prompt_hash=digest.hexdigest()[:12],
    )


class VerdictCache:
    """Content-addressed cache of judge responses, scoped to a contract."""

    def __init__(self, path: Path, contract: JudgeContract, enabled: bool = True):
        self.path = path
        self.contract = contract
        self.enabled = enabled
        self._data: dict[str, str] = {}
        if enabled and path.exists():
            try:
                blob = json.loads(path.read_text())
                if blob.get("contract") == contract.key:
                    self._data = blob.get("entries", {})
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def _hash(rubric: str, payload: str) -> str:
        return hashlib.sha256(f"{rubric}\x00{payload}".encode()).hexdigest()

    def get(self, rubric: str, payload: str) -> str | None:
        if not self.enabled:
            return None
        return self._data.get(self._hash(rubric, payload))

    def put(self, rubric: str, payload: str, response: str) -> None:
        if not self.enabled:
            return
        self._data[self._hash(rubric, payload)] = response

    def flush(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"contract": self.contract.key, "entries": self._data},
            ensure_ascii=False,
        ))
