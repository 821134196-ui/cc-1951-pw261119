"""Command-line interface for coastal_salt.

Subcommands
-----------
verify       run conservation + memory + latency acceptance checks
benchmark    print/write performance and memory benchmarks
serve        start the interactive submission HTTP service
run          evaluate a scheme JSON file and write report + .npy fields
demo         run the built-in 300x900 coastal scheme and print key results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _cmd_verify(args) -> int:
    from .verify import main as verify_main
    return verify_main(["--quick"] if args.quick else [])


def _cmd_benchmark(args) -> int:
    from .benchmark import main as bench_main
    argv = []
    return bench_main()


def _cmd_serve(args) -> int:
    from .server import main as server_main
    return server_main(["--host", args.host, "--port", str(args.port),
                        "--workers", str(args.workers)] +
                       (["--verbose"] if args.verbose else []))


def _cmd_run(args) -> int:
    from .evaluate import evaluate_to_files
    scheme_path = Path(args.scheme)
    out = Path(args.out) if args.out else scheme_path.parent / "evaluation_output"
    report = evaluate_to_files(scheme_path, out)
    print(json.dumps({
        "output_dir": str(out),
        "name": report["scheme"],
        "toe_x_m": report["wedge"]["toe_x_m"],
        "wedge_status": report["wedge"]["status"],
        "closure_rel": report["mass_balance"]["closure_rel"],
        "wells": [{"id": w["id"], "kind": w["kind"],
                   "produced_salinity_g_l": w["produced_salinity_g_l"]}
                  for w in report["wells"]],
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_demo(args) -> int:
    from .examples_scheme import canonical_payload
    from .evaluate import evaluate_scheme
    payload = canonical_payload(profile=args.profile,
                                duration_days=args.days)
    report = evaluate_scheme(payload, include_field=False)
    w = report["wedge"]
    print(f"coastal-salt-eval v{__version__} demo: {report['scheme']}")
    print(f"grid {report['grid']['shape']} cells, "
          f"{report['time']['steps']} steps over {report['time']['duration_days']:.1f} days "
          f"({report['performance']['wall_seconds']:.2f} s)")
    print(f"salt wedge: status={w['status']} toe_x={w['toe_x_m']:.1f} m "
          f"length={w['wedge_length_m']:.1f} m threshold={w['threshold_kg_m3']:.2f} kg/m3")
    for well in report["wells"]:
        sal = well["produced_salinity_g_l"]
        print(f"well {well['id']}: kind={well['kind']} "
              f"produced salinity={('%.3f g/L' % sal) if sal is not None else 'n/a'} "
              f"extracted={well['total_salt_extracted_kg']:.1f} kg")
    mb = report["mass_balance"]
    print(f"mass ledger closure rel={mb['closure_rel']:.3e} "
          f"(M0={mb['M0_kg']:.1f} kg, M1={mb['M1_kg']:.1f} kg)")
    return 0 if mb["closure_rel"] < 1e-7 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coastal-salt",
                                description="Coastal pump-and-injection salt-wedge evaluation")
    p.add_argument("--version", action="version", version=f"coastal-salt {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="run acceptance verification suite")
    pv.add_argument("--quick", action="store_true", help="scenario checks only")
    pv.set_defaults(func=_cmd_verify)

    pb = sub.add_parser("benchmark", help="memory/latency/evaluation benchmarks")
    pb.set_defaults(func=_cmd_benchmark)

    ps = sub.add_parser("serve", help="start HTTP submission service")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.add_argument("--workers", type=int, default=2)
    ps.add_argument("--verbose", action="store_true")
    ps.set_defaults(func=_cmd_serve)

    pr = sub.add_parser("run", help="evaluate a scheme JSON file")
    pr.add_argument("scheme", help="path to scheme JSON")
    pr.add_argument("--out", help="output directory")
    pr.set_defaults(func=_cmd_run)

    pd = sub.add_parser("demo", help="run built-in 300x900 coastal scheme")
    pd.add_argument("--profile", default="standard", choices=["standard", "interactive"])
    pd.add_argument("--days", type=float, default=120.0)
    pd.set_defaults(func=_cmd_demo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
