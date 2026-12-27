#!/usr/bin/env bash
# Push local `main` directly to `origin/main` with backoff retries for transient
# HTTP 403/5xx proxy glitches, then verify byte-for-byte that origin/main == HEAD.
# Never force-pushes and never opens an unmerged side-branch PR.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" != "main" ]]; then
  echo "❌ REFUSED: Active branch is '$BRANCH', expected 'main'." >&2
  echo "   Autonomous runs must land directly on 'main' so the next scheduled thread picks up where this one left off." >&2
  exit 2
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "⚠️  Warning: Working tree has uncommitted changes (not pushed):" >&2
  git status -s >&2
fi

MAX_ATTEMPTS=4
BACKOFF=3

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "[$attempt/$MAX_ATTEMPTS] Syncing & pushing 'main' to origin/main..."
  if [[ "$attempt" -gt 1 ]]; then
    # Warm up GitHub credential helper / connection before retrying transient 403s
    gh repo view --json nameWithOwner,viewerPermission >/dev/null 2>&1 || true
  fi
  if git pull --rebase origin main && git push origin main; then
    LOCAL_SHA="$(git rev-parse HEAD)"
    REMOTE_SHA="$(git ls-remote origin refs/heads/main | awk '{print $1}')"
    if [[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]; then
      COUNTS="$(git rev-list --left-right --count origin/main...HEAD)"
      echo "✅ PUSH VERIFIED: origin/main matches HEAD ($LOCAL_SHA) [ahead/behind: $COUNTS]."
      exit 0
    fi
    echo "⚠️  Remote SHA ($REMOTE_SHA) != local HEAD ($LOCAL_SHA); retrying..." >&2
  else
    echo "⚠️  Push attempt $attempt failed." >&2
  fi
  if [[ "$attempt" -lt "$MAX_ATTEMPTS" ]]; then
    echo "   Sleeping ${BACKOFF}s before retry..." >&2
    sleep "$BACKOFF"
    BACKOFF=$((BACKOFF * 2))
  fi
done

echo "❌ PUSH FAILED after $MAX_ATTEMPTS attempts! Local HEAD is NOT on origin/main — next thread will NOT see this commit." >&2
exit 1
