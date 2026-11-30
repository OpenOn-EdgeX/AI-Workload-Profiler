#!/bin/sh
# proto/onedgex_profile.proto -> onedgex_profile_pb2.py, onedgex_profile_pb2_grpc.py (edge env, grpcio-tools)
cd "$(dirname "$0")" && python -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. proto/onedgex_profile.proto
