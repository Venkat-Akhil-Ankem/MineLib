"""
src/utils/io_utils.py
──────────────────────
Save and load solver results, solutions, and experiment logs.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.solvers.base_solver import Solution


def save_solution(
    solution: Solution,
    instance_name: str,
    output_dir: str = "results",
    extra_meta: Optional[Dict] = None,
) -> str:
    """
    Save a solution to a JSON file.

    File naming: results/<instance>_<solver>_<timestamp>.json

    Returns
    -------
    str
        Path to the saved file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    solver_tag = solution.solver_name.replace(" ", "_").replace("/", "-")
    filename = f"{instance_name}_{solver_tag}_{timestamp}.json"
    filepath = out_dir / filename

    record = solution.to_dict()
    record["instance"] = instance_name
    record["timestamp"] = timestamp
    if extra_meta:
        record.update(extra_meta)

    filepath.write_text(json.dumps(record, indent=2))
    print(f"[IO] Solution saved → {filepath}")
    return str(filepath)


def load_solution(filepath: str) -> Dict:
    """Load a previously saved solution JSON."""
    return json.loads(Path(filepath).read_text())


def save_benchmark_results(
    results: List[Dict],
    output_dir: str = "results",
    filename: Optional[str] = None,
) -> str:
    """Save a list of benchmark result dicts to JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_{timestamp}.json"

    filepath = out_dir / filename
    filepath.write_text(json.dumps(results, indent=2))
    print(f"[IO] Benchmark results saved → {filepath}")
    return str(filepath)


def load_config(config_path: str = "configs/default.yaml") -> Dict:
    """Load a YAML config file."""
    try:
        import yaml
        return yaml.safe_load(Path(config_path).read_text())
    except ImportError:
        raise ImportError("PyYAML required: pip install pyyaml")
    except FileNotFoundError:
        raise FileNotFoundError(f"Config not found: {config_path}")
