"""twinweight —— 同一份稀疏整数量化权重的双向 GEMM 算子项目。

公共入口::

    from twinweight import (
        WeightArtifact, GroupBound, Outlier,
        compile_from_capture, ArtifactStore, load_artifact,
        BoardSpec, load_discovery_page,
        Meter, WorkspaceLedger, plan_direction, plan_pair,
        Operator, run_direction,
        calibrate_direction, qualify_all,
        decide_release, JobDispatcher,
        run_all,
    )

命令行见 ``python3 -m twinweight --help``。
"""
from __future__ import annotations

__version__ = "1.0.0"

from .artifact import (
    ArtifactStore,
    compile_from_capture,
    load_artifact,
    parse_artifact_bytes,
    serialize_artifact,
    write_artifact,
)
from .boards import (
    BoardSpec,
    board_from_capture,
    load_discovery_page,
    write_discovery_page,
)
from .calibrate import DirectionCredential, calibrate_direction, independent_real_output
from .cli import main as cli_main
from .codec import canonical_json, pack_mask_bits, pack_nibbles, sha256_bytes
from .errors import (
    ArtifactCorruptionError,
    ArtifactIntegrityError,
    CalibrationGateError,
    DiscoveryPageError,
    IdentityMismatchError,
    ProtocolViolation,
    ResourceAdmissionError,
    TwinWeightError,
)
from .kernel import ComputeResult, Operator, run_direction
from .model import (
    DIRECTIONS,
    FORWARD,
    TRANSPOSE,
    GroupBound,
    Outlier,
    WeightArtifact,
)
from .release import JobDispatcher, decide_release
from .samples import load_capture, load_tensor, resolve_input
from .workspace import Meter, TilePlan, WorkspaceLedger, plan_direction, plan_pair
from .pipeline import qualify_all, run_all

__all__ = [
    "__version__",
    "DIRECTIONS", "FORWARD", "TRANSPOSE",
    "GroupBound", "Outlier", "WeightArtifact",
    "compile_from_capture", "ArtifactStore", "load_artifact",
    "parse_artifact_bytes", "serialize_artifact", "write_artifact",
    "BoardSpec", "board_from_capture", "load_discovery_page", "write_discovery_page",
    "DirectionCredential", "calibrate_direction", "independent_real_output",
    "ComputeResult", "Operator", "run_direction",
    "Meter", "TilePlan", "WorkspaceLedger", "plan_direction", "plan_pair",
    "JobDispatcher", "decide_release",
    "qualify_all", "run_all",
    "load_capture", "load_tensor", "resolve_input",
    "canonical_json", "pack_mask_bits", "pack_nibbles", "sha256_bytes",
    "TwinWeightError", "ProtocolViolation", "ArtifactIntegrityError",
    "ArtifactCorruptionError", "DiscoveryPageError", "IdentityMismatchError",
    "ResourceAdmissionError", "CalibrationGateError",
    "cli_main", "main",
]


def main() -> int:
    """控制台脚本入口（``twinweight`` 命令）。"""

    return cli_main()
