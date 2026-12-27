#!/bin/sh
# Build the frontend/ localhost dashboard into src/sendit/adapters/ui/dist/.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/frontend"
if [ ! -d node_modules ]; then
    npm ci
fi
npm run build
echo "built $root/src/sendit/adapters/ui/dist"
