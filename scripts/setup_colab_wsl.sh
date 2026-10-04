#!/usr/bin/env bash
# Run only as root in a dedicated Ubuntu 24.04 WSL distribution.
set -euo pipefail
if [[ $(id -u) != 0 ]]; then echo 'Run setup as root in the dedicated distro.' >&2; exit 2; fi
. /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
  echo 'This installer is tested for Ubuntu 24.04 only.' >&2; exit 2
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3.12-venv ca-certificates openssh-client
if ! id -u smremote >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash smremote
fi
# The account has no password and no sudo grant. WSL selects it explicitly.
install -d -m 700 -o smremote -g smremote /home/smremote/.venvs
runuser -u smremote -- python3.12 -m venv /home/smremote/.venvs/colab
runuser -u smremote -- /home/smremote/.venvs/colab/bin/python -m pip install --disable-pip-version-check 'google-colab-cli==0.6.0' 'jupyter-kernel-client==0.15.0' 'typer==0.24.1' 'huggingface-hub==1.15.0'
install -d -m 700 -o smremote -g smremote /home/smremote/.config/colab-cli /home/smremote/.cache/huggingface
runuser -u smremote -- /home/smremote/.venvs/colab/bin/colab version
