"""One command for first-print (ALFRED) vintages: checks FRED_API_KEY is set, then runs `tsp update --alfred --skip-tsp`.
The key is read from the environment only and never written anywhere."""
import os
import shutil
import subprocess
import sys


def main() -> int:
    if not os.environ.get("FRED_API_KEY"):
        print("FRED_API_KEY is not set. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html, then:\n"
              "  export FRED_API_KEY=...   (macOS/Linux)\n  python scripts/fetch_alfred.py")
        return 2
    tsp = shutil.which("tsp")
    cmd = [tsp, "update", "--alfred", "--skip-tsp"] if tsp else [sys.executable, "-m", "tsppredictor", "update", "--alfred", "--skip-tsp"]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
