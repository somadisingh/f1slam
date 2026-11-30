#!/bin/bash
PY=/Users/somaditya/cv-kaggle/f1/.venv/bin/python; PS=~/claude-skill-repos/academic-research-plugin/lib/paper_search.py
cd /Users/somaditya/cv-kaggle/f1/output/research
i=0
while IFS= read -r q; do i=$((i+1));
  for attempt in 1 2 3; do
    $PY $PS --query "$q" --sources arxiv --date-start 2005-01 --max-results 20 --output json > C_scripts/search/q$i.json 2>C_scripts/search/q$i.err
    n=$($PY -I -c "import json;d=json.load(open('C_scripts/search/q$i.json'));print(len(d))" 2>/dev/null)
    if [ "$n" != "0" ] && [ -n "$n" ]; then break; fi; sleep 30; done
  echo "q$i|$(date -u +%FT%TZ)|$q|$n"; sleep 15; done < C_scripts/search/queries.txt
