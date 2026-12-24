#!/bin/sh
# Download a GitHub release asset and check it against a pinned SHA-256.
#
#   tools/fetch-pinned.sh URL SHA256 OUT        (needs curl, sha256sum, and gh with GH_TOKEN set)
#
# A file that matches the pin is used. If it does not, the upstream project may have re-published the
# asset, as TLA+ did with v1.8.0. The file is then used only if it matches the digest GitHub publishes for
# that asset, and the job gets a warning with the new value to pin. A file that matches neither is rejected.
set -eu
url=$1 pin=$2 out=$3

curl -fsSL -o "$out" "$url"
got=$(sha256sum "$out" | cut -d' ' -f1)
[ "$got" = "$pin" ] && exit 0

# URL form: https://github.com/OWNER/REPO/releases/download/TAG/NAME, where TAG may contain slashes.
rest=${url#https://github.com/}
repo=$(echo "$rest" | cut -d/ -f1-2)
name=${url##*/}
tag=${rest#"$repo"/releases/download/}
tag=${tag%/"$name"}
published=$(gh api "repos/$repo/releases" --paginate \
  --jq ".[] | select(.tag_name == \"$tag\") | .assets[] | select(.name == \"$name\") | .digest" || true)

if [ "$published" = "sha256:$got" ]; then
  echo "::warning::$name was re-published upstream and matches GitHub's digest, so it is used. Pin the new value: $got"
  exit 0
fi
echo "::error::$name matches neither its pin ($pin) nor GitHub's published digest (${published:-none})."
rm -f "$out"
exit 1
