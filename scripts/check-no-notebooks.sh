#!/usr/bin/env bash
# Enforces the no-notebook rule in RESEARCH_PLAN.md section 4.1.
# Notebooks are rejected unless their exact path is listed in the allowlist
# (the approval mechanism required by Milestone 0: "CI that rejects unapproved
# .ipynb files").
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel 2>/dev/null)" || {
	echo "check-no-notebooks: not inside a git repository; cannot check." >&2
	exit 2
}
cd "$repo_root"

allowlist=".github/notebook-allowlist.txt"
violations=""

# Tracked, plus untracked-and-not-ignored, matched case-insensitively so that
# .IPYNB and .Ipynb cannot slip through. A gitignored notebook is outside the
# repository and is not checked (RESEARCH_PLAN.md section 4.1).
#
# Scanned in two separate assignments, not one pipeline: under `pipefail` a
# brace group reports only its LAST command's status, so a failing first scan
# would pass silently. core.quotePath=false keeps non-ASCII paths byte-exact so
# that an allowlist entry can match them.
tracked="$(git -c core.quotePath=false ls-files -- ':(icase)*.ipynb')"
untracked="$(git -c core.quotePath=false ls-files --others --exclude-standard -- ':(icase)*.ipynb')"
notebooks="$(printf '%s\n%s\n' "$tracked" "$untracked" | sort -u)"

while IFS= read -r notebook; do
	[ -n "$notebook" ] || continue
	if [ -f "$allowlist" ] && grep -qxF -- "$notebook" "$allowlist"; then
		continue
	fi
	violations="${violations}  ${notebook}"$'\n'
done <<<"$notebooks"

if [ -n "$violations" ]; then
	cat >&2 <<-EOF
		Unapproved notebooks found:

		${violations}
		No .ipynb file is accepted into the authoritative research path.
		Every experiment must be executed through a versioned CLI command
		(RESEARCH_PLAN.md section 4.1).

		If a notebook is required for throwaway exploration only, add its exact
		path to ${allowlist} with a comment explaining why, in the same commit.
		An allowlisted notebook is never gate-eligible evidence.
	EOF
	exit 1
fi

echo "No unapproved notebooks found."
