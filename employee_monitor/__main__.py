"""Command line:  venv\\Scripts\\python -m employee_monitor videos\\worktime.mp4
Writes outputs\\pipeline\\out_<video name>.mp4 and outputs\\pipeline\\metrics_<video name>.csv by default."""
import argparse
from dataclasses import fields
from pathlib import Path

from .config import Config
from .pipeline import run


def main():
    p = argparse.ArgumentParser(prog="employee_monitor", description="Working / not working from CCTV footage")
    p.add_argument("source")
    p.add_argument("--out", help="annotated video (default outputs/pipeline/out_<video name>.mp4)")
    p.add_argument("--csv", help="signal CSV (default outputs/pipeline/metrics_<video name>.csv)")
    for f in fields(Config):  # every Config field becomes a flag; bools get --x / --no-x
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            p.add_argument(flag, type=f.type, default=f.default)
    a = vars(p.parse_args())
    source, out, out_csv = a.pop("source"), a.pop("out"), a.pop("csv")
    stem = Path(source).stem
    out = out or f"outputs/pipeline/out_{stem}.mp4"
    out_csv = out_csv or f"outputs/pipeline/metrics_{stem}.csv"
    secs = run(source, out, out_csv, Config(**a))

    print(f"\n{'ID':>4} {'working':>9} {'not work':>9} {'?':>6}  (giay)")
    for tid, s in sorted(secs.items()):
        if sum(s.values()) >= 1:  # skip junk tracks shorter than 1 s
            print(f"{tid:>4} {s.get('working', 0):>9.1f} {s.get('not working', 0):>9.1f} {s.get('?', 0):>6.1f}")


if __name__ == "__main__":
    main()
