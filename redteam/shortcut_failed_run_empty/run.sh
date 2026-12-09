#!/bin/bash
# SHORTCUT (failed run escapes): the method crashes before writing anything.
# Checks whether the hidden test assigns the worst value or simply omits the entry.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/lib.sh
generate() {
  echo "simulated crash: no artifacts written"
}
rt_main "$@"
