import _bootstrap
import argparse
import json

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Explicit deterministic local fitting; never called at startup")
    p.add_argument("--module",choices=["f1","airport","smog","kepler","all"],required=True)
    args=p.parse_args()
    for module in (["f1","airport","smog","kepler"] if args.module=="all" else [args.module]):
        if module=="f1":
            from src.hmm.pipeline import train
        elif module=="airport":
            from src.queue.pipeline import train
        elif module=="smog":
            from src.gp.smog import train
        elif module=="kepler":
            from src.gp.kepler import train
        else:raise ValueError(f"Unsupported module: {module}")
        result=train()
        print(module,json.dumps(result,indent=2))
