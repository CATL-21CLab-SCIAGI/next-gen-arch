#!/usr/bin/env bash
# Prepare a new node-local directory for the immutable Lean reward runtime.
set -euo pipefail
scratch=${1:?supply a new node-local staging directory}
mkdir -- "$scratch"
cd -- "$scratch"
scratch=$PWD
revision=91adefe6461210c45db016e24d90cbff62062886
module=PaperLib/Meta/Megatheorem
mkdir -p toolchain paperlib/PaperLib/Meta
curl -fLsS --retry 2 https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst -o lean.tar.zst
echo '2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb  lean.tar.zst' | sha256sum -c -
tar --no-same-owner --zstd --strip-components=1 -xf lean.tar.zst -C toolchain
curl -fLsS --retry 2 "https://raw.githubusercontent.com/google-deepmind/formal-papers/$revision/$module.lean" -o "paperlib/$module.lean"
echo "24accd926ba9ca265562d00f47989802571bfd1c8e3dd184b565c39778bdaf2a  paperlib/$module.lean" | sha256sum -c -
cd paperlib
"$scratch/toolchain/bin/lean" --version
"$scratch/toolchain/bin/lean" -j1 -M8192 -o "$module.olean" "$module.lean"
printf 'ARCHLAB_LEAN_BIN=%s\nARCHLAB_LEAN_PAPERLIB=%s\n' "$scratch/toolchain/bin/lean" "$scratch/paperlib"
