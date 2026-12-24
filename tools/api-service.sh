#!/usr/bin/env bash
# Install once. The per-user manager owns the worker, not the SSH session.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=serina-api.service
dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
file="$dir/$name"
mkdir -p "$dir"
if [[ -L $file || ( -e $file && $(head -n1 "$file") != '# Project Serina managed unit' ) ]]; then
    printf 'Review the existing service file %s first.\n' "$file" >&2
    exit 1
fi
[[ -f .local/native/http/.verified && -x .local/native/http/AilaServer && -x .local/native/build/AilaWorker ]] ||
    [[ -x .local/http/AilaServer && -x .local/build/AilaWorker ]] || {
    echo 'Run bash serina.sh api-build first.' >&2
    exit 1
}
tmp=$(mktemp "$dir/.serina-api.XXXXXXXX")
trap 'if [[ -f $tmp ]]; then unlink "$tmp"; fi' EXIT
cat >"$tmp" <<EOF
# Project Serina managed unit
[Unit]
Description=Project Serina API
StartLimitIntervalSec=0

[Service]
Type=notify
WorkingDirectory=${PWD//%/%%}
Environment="PATH=/run/current-system/sw/bin:%h/.local/bin:%h/.nix-profile/bin:/usr/local/bin:/usr/bin:/bin"
Environment=SERINA_TPS=60
ExecStart=/usr/bin/env bash ./serina.sh _api-serve
TimeoutStartSec=180
TimeoutStopSec=40
KillMode=mixed
Restart=always
RestartSec=8
UMask=0077

[Install]
WantedBy=default.target
EOF
changed=no
if ! cmp -s "$tmp" "$file"; then
    mv "$tmp" "$file"
    systemctl --user daemon-reload
    changed=yes
fi
if [[ $(loginctl show-user "$USER" -p Linger --value) != yes ]]; then
    loginctl --no-ask-password enable-linger "$USER" ||
        echo 'User lingering is off. The service will start when you log in.' >&2
fi
systemctl --user enable --quiet "$name"
if [[ $changed == yes ]] && systemctl --user is-active --quiet "$name"; then
    systemctl --user restart "$name"
else
    systemctl --user start "$name"
fi
systemctl --user show "$name" --property=StatusText --value
