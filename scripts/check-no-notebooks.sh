#!/usr/bin/env bash
# Enforces the no-notebook rule in RESEARCH_PLAN.md section 4.1.
# Notebooks are rejected unless their exact path is listed in the allowlist.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

allowlist=".github/notebook-allowlist.txt"
violations=""

while IFS= read -r notebook; do
	[ -n "$notebook" ] || continue
	if [ -f "$allowlist" ] && grep -qxF -- "$notebook" "$allowlist"; then
		continue
	fi
	violations="${violations}  ${notebook}"$'\n'
done <<<"$(git ls-files -- '*.ipynb')"

if [ -n "$violations" ]; then
	cat >&2 <<-EOF
		Unapproved notebooks found:

		${violations}
		No .ipynb file is accepted into the authoritative research path.
		Every experiment must be executed through a versioned CLI command
		(RESEARCH_PLAN.md section 4.1).

		If a notebook is required for throwaway exploration only, add its exact
		path to ${allowlist} with a comment explaining why, in the same commit.
	EOF
	exit 1
fi

echo "No unapproved notebooks found."
