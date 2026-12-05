#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${1:-$HOME/.local/bin}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJ="$REPO_ROOT/src/Clef.Cli/clef.fsproj"

mkdir -p "$INSTALL_DIR"
dotnet publish "$PROJ" -c Release -p:PublishAot=true -p:StripSymbols=true -o "$INSTALL_DIR"
"$INSTALL_DIR/clef" install-shims --dir "$INSTALL_DIR"

LSP_PROJ="$(dirname "$REPO_ROOT")/clef/src/Clef.LSP/Clef.LSP.fsproj"
if [ -f "$LSP_PROJ" ]; then
  dotnet publish "$LSP_PROJ" -c Release -p:PublishAot=true -p:StripSymbols=true -p:InvariantGlobalization=true -o "$INSTALL_DIR"
fi

echo "Installed:"
echo "  clef     -> $INSTALL_DIR/clef"
echo "  clefx    -> $INSTALL_DIR/clefx"
if [ -f "$INSTALL_DIR/clef-lsp" ]; then
  echo "  clef-lsp -> $INSTALL_DIR/clef-lsp"
fi
