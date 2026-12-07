#!/usr/bin/env bash
# List all accepted runs from the selected SAM3 container as JSONL.
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
container=${SAM3_CONTAINER:-}
if [[ -z "$container" ]]; then
  running=$(docker ps -q)
  matches=()
  if [[ -n "$running" ]]; then
    mapfile -t ids <<< "$running"
    # The launcher sets this database path for project and standalone services.
    names=$(docker inspect --type container --format '{{range .Config.Env}}{{if eq (index (split . "=") 0) "SGLANG_SAM3_DB_PATH"}}{{$.Name}}{{end}}{{end}}' "${ids[@]}")
    while IFS= read -r name; do
      if [[ -n "$name" ]]; then
        matches+=("${name#/}")
      fi
    done <<< "$names"
  fi
  case ${#matches[@]} in
    0)
      echo '未发现配置了 SAM3 任务库的运行中容器。可用 SAM3_CONTAINER 指定容器名。' >&2
      exit 1
      ;;
    1) container=${matches[0]} ;;
    *)
      echo '发现多个 SAM3 实例，请用 SAM3_CONTAINER 指定其中一个' >&2
      printf '  %s\n' "${matches[@]}" >&2
      exit 1
      ;;
  esac
fi
exec docker exec -i "$container" python3 - --all "$@" < "$script_dir/sam3_get_task.py"
