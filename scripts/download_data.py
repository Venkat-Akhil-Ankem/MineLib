"""
scripts/download_data.py
─────────────────────────
Helper script to download MineLib instance files.

MineLib datasets must be downloaded manually from:
  https://mansci-web.uai.cl/minelib/Datasets.xhtml

This script attempts to download the instance files programmatically.
If the server blocks automated downloads, it prints instructions for
manual download.

Usage:
    python scripts/download_data.py --instance all
    python scripts/download_data.py --instance kd --problem upit
"""

import argparse
import sys
from pathlib import Path

import requests

# ─── Known MineLib instance URLs ─────────────────────────────────────────────
# These are the standard instance names. URLs may need updating if the
# MineLib website changes its structure.

BASE_URL = "https://mansci-web.uai.cl/minelib"

INSTANCES = {
    # Format: "name": {"upit": url, "cpit": url, "pcpsp": url}
    "mclaughlin": {
        "upit":  f"{BASE_URL}/Instances/mclaughlin.upit",
        "cpit":  f"{BASE_URL}/Instances/mclaughlin.cpit",
        "pcpsp": f"{BASE_URL}/Instances/mclaughlin.pcpsp",
    },
    "kd": {
        "upit":  f"{BASE_URL}/Instances/kd.upit",
        "cpit":  f"{BASE_URL}/Instances/kd.cpit",
    },
    "marvin": {
        "upit":  f"{BASE_URL}/Instances/marvin.upit",
        "cpit":  f"{BASE_URL}/Instances/marvin.cpit",
        "pcpsp": f"{BASE_URL}/Instances/marvin.pcpsp",
    },
    "zuck_small": {
        "upit": f"{BASE_URL}/Instances/zuck_small.upit",
    },
    "zuck_medium": {
        "upit": f"{BASE_URL}/Instances/zuck_medium.upit",
    },
    "p4hd": {
        "cpit":  f"{BASE_URL}/Instances/p4hd.cpit",
        "pcpsp": f"{BASE_URL}/Instances/p4hd.pcpsp",
    },
    "sm2": {
        "pcpsp": f"{BASE_URL}/Instances/sm2.pcpsp",
    },
}

MANUAL_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════╗
║            MineLib Manual Download Instructions             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1. Visit: https://mansci-web.uai.cl/minelib/Datasets.xhtml ║
║                                                              ║
║  2. Download the desired .upit / .cpit / .pcpsp files        ║
║                                                              ║
║  3. Place them in:  data/raw/                                ║
║                                                              ║
║  Available instances:                                        ║
║    mclaughlin  (UPIT, CPIT, PCPSP)                           ║
║    kd          (UPIT, CPIT)                                  ║
║    marvin      (UPIT, CPIT, PCPSP)                           ║
║    p4hd        (CPIT, PCPSP)                                 ║
║    sm2         (PCPSP)                                       ║
║    zuck_small  (UPIT)                                        ║
║    zuck_medium (UPIT)                                        ║
║    zuck_large  (UPIT)                                        ║
║    w23         (UPIT)  — very large                          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


def download_instance(name: str, problem: str, output_dir: Path) -> bool:
    """Attempt to download a single instance file."""
    if name not in INSTANCES:
        print(f"  [!] Unknown instance: '{name}'")
        return False
    if problem not in INSTANCES[name]:
        print(f"  [!] Instance '{name}' has no {problem.upper()} variant.")
        return False

    url = INSTANCES[name][problem]
    filename = output_dir / f"{name}.{problem}"

    if filename.exists():
        print(f"  [✓] Already exists: {filename}")
        return True

    print(f"  Downloading {name}.{problem} ... ", end="", flush=True)
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        filename.write_bytes(resp.content)
        print(f"✓  ({len(resp.content):,} bytes)")
        return True
    except Exception as e:
        print(f"✗  Failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download MineLib instance files",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--instance", default="all",
        help="Instance name (e.g., 'kd', 'marvin') or 'all' to download all.",
    )
    parser.add_argument(
        "--problem", default="all",
        help="Problem type: 'upit' | 'cpit' | 'pcpsp' | 'all'",
    )
    parser.add_argument(
        "--output-dir", default="data/raw",
        help="Directory to save downloaded files.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instances_to_get = list(INSTANCES.keys()) if args.instance == "all" else [args.instance]
    problems_to_get = ["upit", "cpit", "pcpsp"] if args.problem == "all" else [args.problem]

    print(f"\n[MineLib Downloader] Output: {output_dir}\n")
    success, fail = 0, 0
    for inst in instances_to_get:
        for prob in problems_to_get:
            if inst in INSTANCES and prob in INSTANCES[inst]:
                ok = download_instance(inst, prob, output_dir)
                if ok:
                    success += 1
                else:
                    fail += 1

    print(f"\nDownloaded: {success}  Failed: {fail}")
    if fail > 0:
        print(MANUAL_INSTRUCTIONS)


if __name__ == "__main__":
    main()
