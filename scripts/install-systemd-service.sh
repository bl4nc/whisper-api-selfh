#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="whisper-api.service"
SERVICE_SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/deploy/systemd/${SERVICE_NAME}"
SERVICE_TARGET="/etc/systemd/system/${SERVICE_NAME}"

install -m 0644 "${SERVICE_SOURCE}" "${SERVICE_TARGET}"
systemctl daemon-reload
systemctl enable --now "${SERVICE_NAME}"
systemctl status --no-pager "${SERVICE_NAME}"
