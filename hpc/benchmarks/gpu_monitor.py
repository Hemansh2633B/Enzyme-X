"""GPU snapshot via nvidia-smi; reports unavailable honestly (no fabrication)."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess


def main() -> int:
    exe = shutil.which("nvidia-smi")
    if not exe:
        print(json.dumps({"available": False, "reason": "nvidia-smi not found"}, indent=2))
        return 0
    completed = subprocess.run(
        [
            exe,
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if completed.returncode != 0:
        print(json.dumps({"available": False, "reason": "nvidia-smi query failed"}, indent=2))
        return 0
    gpus = []
    for row in csv.reader(io.StringIO(completed.stdout)):
        if len(row) >= 5:
            gpus.append(
                {
                    "index": row[0].strip(),
                    "name": row[1].strip(),
                    "memory_used_mib": row[2].strip(),
                    "memory_total_mib": row[3].strip(),
                    "utilization_gpu_percent": row[4].strip(),
                }
            )
    print(json.dumps({"available": True, "gpus": gpus}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
