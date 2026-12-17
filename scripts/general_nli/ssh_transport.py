"""Open the documented, pinned SSH connection without logging credential material."""

import os
import logging
import json
import socket
from pathlib import Path

import paramiko


ROOT = Path(__file__).resolve().parents[2]


def connect():
    logging.getLogger("paramiko.transport").setLevel(logging.CRITICAL)
    cfg = {}
    secret = Path(os.environ.get("AB_SSH_ENV_FILE", str(ROOT / ".env.ssh.local")))
    for line in secret.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            cfg[name.strip()] = value
    client = paramiko.SSHClient()
    client.load_host_keys(str(ROOT / "configs/server_ssh_known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    route = ROOT / "outputs/general_nli/backend/native_route.json"
    tunnel = None
    if route.is_file():
        try:
            port = int(json.loads(route.read_bytes())["port"])
            if 1 <= port <= 65535:
                tunnel = socket.create_connection(("127.0.0.1", port), timeout=5)
        except (OSError, ValueError, KeyError):
            pass
    try:
        client.connect(cfg["AB_SSH_HOST"], port=int(cfg["AB_SSH_PORT"]), username=cfg["AB_SSH_USER"],
                       password=cfg["AB_SSH_PASSWORD"], timeout=15, banner_timeout=15, auth_timeout=15,
                       allow_agent=False, look_for_keys=False, sock=tunnel)
    except BaseException:
        client.close()
        if tunnel is not None:
            tunnel.close()
        raise
    client.get_transport().set_keepalive(30)
    return client
