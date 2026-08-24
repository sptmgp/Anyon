#!/usr/bin/env python3
"""
Anyon Circuit Language — command-line compiler/runner.

Usage:
    python3 cli.py examples/bell.anyon
    python3 cli.py examples/bell.anyon --shots 1000
"""
import argparse
import json
import sys

from sdk import Circuit
from parser import ParseError
from compiler import CompileError
from lexer import LexError


def main():
    ap = argparse.ArgumentParser(description="Compile and run an .anyon circuit file")
    ap.add_argument("file", help="path to a .anyon source file")
    ap.add_argument("--shots", type=int, default=None, help="number of measurement shots to sample")
    ap.add_argument("--emit-json", action="store_true", help="print the compiled circuit JSON instead of running it")
    args = ap.parse_args()

    try:
        circuit = Circuit.from_file(args.file)
    except (LexError, ParseError, CompileError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.emit_json:
        print(json.dumps(circuit.columns, indent=2))
        return

    result = circuit.run(shots=args.shots)
    print(f"{args.file}: {circuit.num_qubits} qubits, {len(circuit.columns)} gate columns")
    print(f"computed in {result['ms']:.3f} ms ({result['backend']})")
    print("probabilities:")
    for idx, p in enumerate(result["probabilities"]):
        if p > 1e-6:
            state = format(idx, f"0{circuit.num_qubits}b")
            print(f"  |{state}>  {p:.4f}")
    if "counts" in result:
        print(f"shot counts ({args.shots} shots): {result['counts']}")


if __name__ == "__main__":
    main()
