"""Run the synthetic review or an explicitly supplied development manifest."""

import argparse
import json

import torch
from threadpoolctl import threadpool_limits

from .data import load, parse, repartition, synthetic
from .experiment import run_grouped, run_main
from .neural import SMOKE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--main", metavar="NPZ", help="stratified development manifest")
    mode.add_argument("--grouped", metavar="NPZ", help="source-group development manifest")
    parser.add_argument("--second", metavar="NPZ", help="second fold vector, same row order")
    parser.add_argument("--details", action="store_true", help="print aggregate JSON to stdout")
    args = parser.parse_args()
    if args.second and not args.main:
        parser.error("--second requires --main")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.main:
            data = load(args.main, False)
            other = repartition(data, args.second) if args.second else None
            report = {"stratified": run_main(data, other)}
        elif args.grouped:
            report = {"grouped": run_grouped(load(args.grouped, True))}
        else:
            report = {
                "synthetic_stratified": run_main(parse(synthetic(), False), seeds=(42,), cfg=SMOKE),
                "synthetic_grouped": run_grouped(
                    parse(synthetic(True), True), seeds=(42,), cfg=SMOKE, draws=50
                ),
            }
    if args.details:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        for protocol, result in report.items():
            print(protocol, "OK | runs", len(result["runs"]), "| five folds per run")


if __name__ == "__main__":
    main()
