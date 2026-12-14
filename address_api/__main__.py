"""
Start the server:
    python -m address_api                 -> port from config (default 8002)
    python -m address_api --port 8005     -> another port
"""
import argparse
import socket
import sys

import uvicorn

from .config import settings


def port_is_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sikkim Address Parser API (Gemma)")
    ap.add_argument("--host", default=settings.host)
    ap.add_argument("--port", type=int, default=settings.port)
    args = ap.parse_args()

    if not port_is_free(args.host, args.port):
        print(f"Port {args.port} is already used by another program.\n"
              f"Start on another port, e.g.:  python -m address_api --port {args.port + 1}")
        sys.exit(1)

    print(f"Address Parser API on http://{args.host}:{args.port}  (docs: /docs)")
    uvicorn.run("address_api.main:app", host=args.host, port=args.port)
