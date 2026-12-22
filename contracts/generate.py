"""Regenerate the Python code for telemetry.proto.

Run:  python -m contracts.generate
"""

import pathlib
import sys

import grpc_tools
from grpc_tools import protoc

ROOT = pathlib.Path(__file__).resolve().parent.parent


def generate(out_dir=ROOT):
    include = pathlib.Path(grpc_tools.__file__).parent / "_proto"
    return protoc.main([
        "protoc", f"-I{ROOT}", f"-I{include}",
        f"--python_out={out_dir}", f"--grpc_python_out={out_dir}",
        "contracts/telemetry.proto",
    ])


if __name__ == "__main__":
    sys.exit(generate())
