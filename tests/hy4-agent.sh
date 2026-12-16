#!/bin/sh
# Exercise a real tool round trip, without a saved model answer.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p build
project=$(mktemp -d "$root/build/hy4-agent.XXXXXXXX")
echo "Inspect the result in $project" >&2
ticket=$(openssl rand -hex 4)
printf 'ticket=%s\nstate=pending\nretries=3\n' "$ticket" >"$project/settings.txt"
./ds4-agent --hy4 --chdir "$project" --non-interactive -n 192 \
    -p 'Read settings.txt. Use edit to change only state=pending to state=ready. Reply with just the ticket value, no label or explanation.' \
    >"$project.reply" 2>"$project.log" || { tail -20 "$project.log" >&2; exit 1; }
grep -Eq '^ds4-agent: (pre-)?read settings[.]txt$' "$project.log"
grep -q '^ds4-agent: edit ' "$project.log"
printf '%s\n' "$ticket" | cmp - "$project.reply"
printf 'ticket=%s\nstate=ready\nretries=3\n' "$ticket" | cmp - "$project/settings.txt"
echo 'Verified a live read, edit and ticket reply.'
