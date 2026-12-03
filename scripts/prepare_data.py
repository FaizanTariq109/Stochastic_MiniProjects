import _bootstrap
import argparse
from src.data.prepare import prepare

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Offline schema-checked preparation of registered raw files")
    p.add_argument("--module",choices=["f1","airport","smog","kepler","all"],required=True)
    a=p.parse_args()
    prepare(["f1","airport","smog","kepler"] if a.module=="all" else [a.module])
