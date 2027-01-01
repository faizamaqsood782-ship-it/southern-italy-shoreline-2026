"""Extract every unit from the composites on disk, several at a time.

Usage:
    python scripts/extract_all.py [workers]
"""
import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import extract_2026

ROOT = Path(__file__).resolve().parents[1]


def one(stem: str) -> str:
    sys.argv = ["extract_2026.py", "--config", str(ROOT / "config" / "units" / f"{stem}.yaml")]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            extract_2026.main()
    except Exception as error:  # one unit must not stop the others
        return f"FAILED {stem}: {error!r}"
    return out.getvalue().strip()


if __name__ == "__main__":
    composites = ROOT / "data" / "processed" / "composites_sentinel2"
    stems = [p.stem for p in (ROOT / "config" / "units").glob("s26_*.yaml")]
    stems = [s for s in stems if (composites / f"{s}_sentinel2_2026.tif").exists()]
    stems.sort(key=lambda s: -(composites / f"{s}_sentinel2_2026.tif").stat().st_size)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        results = list(pool.map(one, stems))
    print("\n".join(results))
    failed = sum(r.startswith("FAILED") for r in results)
    print(f"{len(results) - failed} of {len(results)} units extracted")
    sys.exit(bool(failed))
