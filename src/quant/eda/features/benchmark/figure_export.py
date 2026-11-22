"""Safe, reproducible Matplotlib export primitive for research figures."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure


def export_figure(
    figure: Figure,
    *,
    output_directory: str | Path,
    basename: str,
    dpi: int = 300,
) -> list[dict[str, Any]]:
    """Write one PNG/SVG/PDF set without overwriting existing output files.

    ``basename`` excludes its extension. Output hashes are computed from saved
    bytes, and PNG uses explicit DPI metadata.
    """
    if not isinstance(basename, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", basename
    ):
        raise ValueError("basename must be a safe descriptive filename stem")
    if type(dpi) is not int or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"{basename}.{ext}" for ext in ("png", "svg", "pdf")]
    collisions = [str(path) for path in paths if path.exists()]
    if collisions:
        raise FileExistsError(f"refusing to overwrite figure export(s): {collisions}")
    try:
        for path in paths:
            figure.savefig(
                path, dpi=dpi if path.suffix == ".png" else None, bbox_inches="tight"
            )
        outputs = []
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"figure export missing or empty: {path}")
            outputs.append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "dpi": dpi if path.suffix == ".png" else None,
                }
            )
        return outputs
    finally:
        # Keep the Matplotlib figure lifecycle bounded even on export failure.
        import matplotlib.pyplot as plt

        plt.close(figure)
