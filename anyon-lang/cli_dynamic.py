#!/usr/bin/env python3
"""
Anyon dynamic circuit runner.

Usage:
    python3 cli_dynamic.py examples/teleportation.anyon --shots 4000
"""
import argparse
import sys

from dynamic_lang import compile_dynamic_source, DynamicParseError
from compiler import CompileError


def main():
    ap = argparse.ArgumentParser(description="Compile and run a dynamic (measure/if) .anyon file")
    ap.add_argument("file")
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    with open(args.file) as f:
        source = f.read()

    try:
        n_qubits, n_clbits, instructions = compile_dynamic_source(source)
    except (DynamicParseError, CompileError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    from dynamic_engine import run_shots
    counts = run_shots(instructions, n_qubits, n_clbits, shots=args.shots, seed=args.seed)

    print(f"{args.file}: {n_qubits} qubits, {n_clbits} clbits, {args.shots} shots")
    print("classical register outcomes (c0, c1, ...): count")
    for key in sorted(counts.keys()):
        print(f"  {key}: {counts[key]}")


if __name__ == "__main__":
    main()
