#!/usr/bin/env bash
set -euo pipefail
exec python3 -u -c 'from sglang.cli.main import main; main()' serve "$@"
