"""读取离线采集样本并核对负载摘要（与仓库根 ``materials.py`` 同一协议）。

这里独立实现一份，使 twinweight 作为已安装包时也能读取样本；
根目录的 ``materials.py`` 仍保持“只读取、不解释算子结果”的原职责。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .codec import tensor_payload_sha256
from .errors import ArtifactCorruptionError, ProtocolViolation


@dataclass(frozen=True)
class SampleTensor:
    name: str
    array: np.ndarray
    sha256: str
    doc: dict[str, Any]


def samples_dir(default_root: Path | str | None = None) -> Path:
    if default_root is not None:
        return Path(default_root) / "samples"
    return Path(__file__).resolve().parent.parent / "samples"


def load_capture(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path) if path else samples_dir() / "capture.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolViolation(f"无法读取采集清单 {path}: {exc}", reason="capture_unreadable") from exc


def load_tensor(name: str, directory: Path | str | None = None) -> SampleTensor:
    """读取一个张量并核对线上负载形状、类型与 SHA-256 摘要。"""

    directory = Path(directory) if directory else samples_dir()
    return load_tensor_path(directory / f"{name}.json", name=name)


def load_tensor_path(path: Path | str, *, name: str | None = None) -> SampleTensor:
    """读取任意路径上的张量文档（与样本同构：dtype/shape/values/sha256）。"""

    path = Path(path)
    label = name or path.stem
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProtocolViolation(f"缺少张量文件 {path}: {exc}", reason="tensor_missing") from exc
    except json.JSONDecodeError as exc:
        raise ArtifactCorruptionError(
            f"张量 {label} JSON 截断/损坏: {exc}", reason="sample_json_truncated", name=label
        ) from exc

    values = doc["values"]
    digest = tensor_payload_sha256(values)
    expected = doc.get("sha256")
    if expected and digest != expected:
        raise ArtifactCorruptionError(
            f"数据摘要不符 {label}: 计算 {digest} != 线上 {expected}",
            reason="sample_checksum_mismatch",
            name=label,
            expected=expected,
            actual=digest,
        )
    try:
        array = np.asarray(values, dtype=doc["dtype"])
    except (TypeError, ValueError) as exc:
        raise ProtocolViolation(f"张量 {label} dtype 无法解释: {doc.get('dtype')}",
                                reason="bad_dtype") from exc
    if "shape" in doc and list(array.shape) != list(doc["shape"]):
        raise ProtocolViolation(
            f"数据维度不符 {label}: {array.shape} != {doc['shape']}",
            reason="shape_mismatch",
        )
    return SampleTensor(name=label, array=array, sha256=expected or digest, doc=doc)


def resolve_input(
    spec: str,
    samples_directory: Path | str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """把请求输入描述解析为整数数组与可核对指纹。

    ``spec`` 可以是 samples 目录里的张量名（如 ``x_class``）、
    张量 JSON 路径或 ``.npy`` 路径。
    """

    p = Path(spec)
    if p.suffix == ".npy":
        if not p.exists():
            raise ProtocolViolation(f"缺少 npy 输入: {p}", reason="input_missing")
        arr = np.load(p, allow_pickle=False)
        return np.asarray(arr), {"kind": "npy_path", "path": str(p),
                                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    if p.suffix == ".json" or (p.is_file() and p.suffix == ""):
        # 显式 JSON 路径（不存在时 load_tensor_path 会给出明确缺失错误）。
        t = load_tensor_path(p)
        return t.array, {"kind": "tensor_json", "name": t.name, "path": str(p),
                         "sha256": t.sha256, "dtype": str(t.array.dtype),
                         "shape": list(t.array.shape)}
    # 当作 samples 目录里的张量名。
    t = load_tensor(spec, samples_directory)
    return t.array, {"kind": "sample_name", "name": t.name,
                     "path": str(Path(samples_directory) / f"{spec}.json")
                     if samples_directory else None,
                     "sha256": t.sha256, "dtype": str(t.array.dtype), "shape": list(t.array.shape)}
