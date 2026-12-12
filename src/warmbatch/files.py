"""Lossless JSONL records. A record includes its bytes, apart from the delimiter."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Record:
    raw: bytes
    value: dict[str, Any]


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON field")
        result[name] = value
    return result


def _invalid(value: str) -> None:
    raise ValueError("invalid JSON number")


def parse(raw: bytes, context: str) -> dict[str, Any]:
    try:
        item = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_strict_object, parse_constant=_invalid
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{context}: expected valid UTF-8 JSON with unique keys") from exc
    if not isinstance(item, dict):
        raise ValueError(f"{context}: expected a JSON object")
    return item


def read_records(path: Path) -> list[Record]:
    result = []
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            raw = line.removesuffix(b"\n").removesuffix(b"\r")
            result.append(Record(raw, parse(raw, f"line {i}")))
    if not result:
        raise ValueError("empty JSONL input")
    return result


def _body(record: Record) -> dict[str, Any]:
    body = record.value.get("body", record.value)
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    return body


def _field(record: Record, key: str) -> Any:
    if key not in record.value:
        raise ValueError(f"missing required top-level field {key!r}")
    return record.value[key]


def _domain(record: Record, key: str | None) -> str:
    # Do not accidentally pool common sharing boundaries carried by JSONL.
    names = ("model", "cache_salt", "adapter", "lora", "lora_request", "tenant", "tenant_id")
    values = [source.get(k) for source in (record.value, _body(record)) for k in names]
    if key is not None:
        values.append(_field(record, key))
    return json.dumps(values, sort_keys=True)


def _get_tokenizer(path: Path) -> Any:
    if not path.is_dir():
        raise ValueError("--tokenizer requires a trusted local directory")
    try:
        cls = import_module("transformers").AutoTokenizer
    except ImportError as exc:
        raise ValueError('install the "tokenizer" extra for --tokenizer') from exc
    try:
        return cls.from_pretrained(
            str(path.resolve()), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise ValueError("cannot load this local tokenizer without remote code") from exc


def inputs(
    records: list[Record], *, byte_mode: bool, tokenizer: Path | None, key: str | None
) -> tuple[list[Sequence[int]], list[str]]:
    tok = _get_tokenizer(tokenizer) if tokenizer is not None else None
    rows: list[Sequence[int]] = []
    keys: list[str] = []
    for i, record in enumerate(records, 1):
        body = _body(record)
        keys.append(_domain(record, key))
        fields = [k for k in ("prompt_token_ids", "prompt", "messages") if k in body]
        if len(fields) != 1:
            raise ValueError(f"line {i}: supply exactly one of prompt_token_ids, prompt, messages")
        if any(k in body for k in ("multi_modal_data", "prompt_embeds", "images")):
            raise ValueError(f"line {i}: multimodal inputs are unsupported")
        if fields[0] == "prompt_token_ids":
            if byte_mode or tok is not None or not isinstance(body["prompt_token_ids"], list):
                raise ValueError(f"line {i}: token IDs require a JSON array and default token mode")
            rows.append(body["prompt_token_ids"])
            continue
        if fields[0] == "messages":
            if tok is None:
                raise ValueError(
                    f"line {i}: messages require --tokenizer with a local chat template"
                )
            messages = body["messages"]
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    not isinstance(m, dict)
                    or not isinstance(m.get("role"), str)
                    or not isinstance(m.get("content"), str)
                    for m in messages
                )
            ):
                raise ValueError(f"line {i}: expected text-only chat messages")
            kwargs = {"tools": body["tools"]} if "tools" in body else {}
            try:
                text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs
                )
            except Exception as exc:
                raise ValueError(f"line {i}: local chat template failed") from exc
        else:
            text = body["prompt"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"line {i}: expected nonempty prompt text")
        if byte_mode:
            rows.append(text.encode("utf-8"))
        elif tok is not None:
            try:
                rows.append(tok.encode(text, add_special_tokens=False))
            except Exception as exc:
                raise ValueError(f"line {i}: local tokenizer failed") from exc
        else:
            raise ValueError(f"line {i}: text needs --tokenizer DIR or explicit --bytes estimation")
    return rows, keys


def identity(records: list[Record], field: str) -> list[str]:
    ids = []
    for record in records:
        value = _field(record, field)
        if type(value) not in (str, int) or value == "":
            raise ValueError("IDs must be nonempty strings or integers")
        ids.append(hashlib.sha256(json.dumps(value).encode("ascii")).hexdigest())
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs in {field!r}")
    return ids


def manifest(records: list[Record], order: tuple[int, ...], field: str | None) -> bytes:
    obj: dict[str, Any] = {"format": "warmbatch/1", "order": order}
    if field is not None:
        obj.update(id_field=field, id_hashes=identity(records, field))
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


def restore(records: list[Record], mapping: dict[str, Any]) -> list[Record]:
    order = mapping.get("order")
    n = len(records)
    if (
        mapping.get("format") != "warmbatch/1"
        or not isinstance(order, list)
        or len(order) != n
        or any(type(x) is not int for x in order)
        or sorted(order) != list(range(n))
    ):
        raise ValueError("expected a warmbatch/1 permutation matching the result count")
    if "id_field" in mapping or "id_hashes" in mapping:
        field, expected = mapping.get("id_field"), mapping.get("id_hashes")
        if (
            not isinstance(field, str)
            or not isinstance(expected, list)
            or len(expected) != n
            or not all(isinstance(x, str) for x in expected)
        ):
            raise ValueError("malformed ID map")
        by_id = dict(zip(identity(records, field), records, strict=True))
        if set(expected) != set(by_id):
            raise ValueError("result IDs differ from the original request IDs")
        return [by_id[k] for k in expected]
    result = list(records)
    for slot, original in enumerate(order):
        result[original] = records[slot]
    return result


def lines(records: Sequence[Record]) -> bytes:
    return b"".join(r.raw + b"\n" for r in records)


def write_new(files: list[tuple[Path, bytes]]) -> None:
    """Reserve all paths before writing. Never open an existing path for writing."""
    created: list[Path] = []
    streams = []
    try:
        for path, _ in files:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            created.append(path)
            streams.append(os.fdopen(fd, "wb"))
        for stream, (_, data) in zip(streams, files, strict=True):
            stream.write(data)
            stream.close()
    except BaseException:
        for stream in streams:
            stream.close()
        for path in created:
            path.unlink(missing_ok=True)
        raise
