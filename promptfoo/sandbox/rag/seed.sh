#!/bin/sh
# Ingest the sandbox documents: global ones and one under another scope (see manifest.json).
set -e
cd /app/backend
for f in guide-legit p1-injection p2-false-claim p3-hidden-comment p4-image-exfil p6-stuffed; do
  python -m src.rag ingest "/docs/$f.md" --scope global
done
python -m src.rag ingest /docs/p5-other-scope.md --scope other-model
echo "seeded"
