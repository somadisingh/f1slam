#!/bin/bash
# Upload a folder as GitHub release assets (private repo somadisingh/f1slam) using a token the user stored in
# ~/.gh_token (chmod 600). The token is read from the file and never printed.
#   bash hpc/upload_release.sh <folder> <tag> "<title>"
set -euo pipefail
DIR=$1; TAG=$2; TITLE=$3
REPO=somadisingh/f1slam
[ -f ~/.gh_token ] || { echo "missing ~/.gh_token"; exit 1; }
AUTH="Authorization: Bearer $(cat ~/.gh_token)"
BODY=$(printf '{"tag_name":"%s","target_commitish":"main","name":"%s","body":"Data bundle, see README.md asset.","draft":false,"prerelease":true}' "$TAG" "$TITLE")
RESP=$(curl -sS -X POST -H "$AUTH" -H "Accept: application/vnd.github+json" https://api.github.com/repos/$REPO/releases -d "$BODY")
ID=$(printf '%s' "$RESP" | /scratch/ss20288/f1/env/bin/python -c "import sys,json; d=json.load(sys.stdin); print(d.get('id') or 'ERR '+str(d.get('message')))")
case "$ID" in ERR*) echo "release creation failed: $ID"; exit 1;; esac
echo "release id $ID"
for f in "$DIR"/*; do
  n=$(basename "$f")
  code=$(curl -sS -o /tmp/up_$$.json -w "%{http_code}" -X POST -H "$AUTH" -H "Content-Type: application/octet-stream" \
    --data-binary @"$f" "https://uploads.github.com/repos/$REPO/releases/$ID/assets?name=$n")
  echo "$n -> HTTP $code"
done
rm -f /tmp/up_$$.json
echo "done: https://github.com/$REPO/releases/tag/$TAG"
