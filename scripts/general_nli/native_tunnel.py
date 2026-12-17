"""Keep a loopback route to the documented SSH server using Windows OpenSSH."""

import json
import os
from pathlib import Path
import shutil
import socket
import threading
import time

from winpty import PtyProcess


ROOT = Path(__file__).resolve().parents[2]
ROUTE = ROOT / "outputs/general_nli/backend/native_route.json"


def settings():
    path = Path(os.environ.get("AB_SSH_ENV_FILE", str(ROOT / ".env.ssh.local")))
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


def start(cfg, port):
    ssh = shutil.which("ssh.exe")
    if not ssh:
        raise RuntimeError("Windows OpenSSH unavailable")
    arguments = [ssh, "-F", "NUL", "-T", "-N", "-o", "StrictHostKeyChecking=yes",
                 "-o", "UserKnownHostsFile=" + str(ROOT / "configs/server_ssh_known_hosts"),
                 "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no",
                 "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=15",
                 "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                 "-o", "ServerAliveCountMax=3", "-p", cfg["AB_SSH_PORT"],
                 "-L", f"127.0.0.1:{port}:127.0.0.1:22",
                 cfg["AB_SSH_USER"] + "@" + cfg["AB_SSH_HOST"]]
    child = PtyProcess.spawn(arguments, cwd=str(ROOT), dimensions=(24, 160))
    def respond():
        prompt = ""
        sent = False
        try:
            while child.isalive():
                chunk = child.read(512)
                if not chunk:
                    return
                prompt = (prompt + chunk)[-512:]
                if not sent and "password:" in prompt.lower():
                    child.write(cfg["AB_SSH_PASSWORD"] + "\r")
                    sent = True
                    prompt = ""
        except (OSError, EOFError):
            return
    threading.Thread(target=respond, daemon=True).start()
    return child


def ready(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as stream:
            stream.settimeout(3)
            return stream.recv(120).startswith(b"SSH-")
    except OSError:
        return False


def main():
    cfg = settings()
    ROUTE.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    route = {"port":port, "owner_pid":os.getpid()}
    attempts = 0
    try:
        while True:
            child = start(cfg, port)
            try:
                for _ in range(20):
                    if not child.isalive() or ready(port):
                        break
                    time.sleep(1)
                if child.isalive() and ready(port):
                    temp = ROUTE.with_suffix(".pending")
                    temp.write_text(json.dumps(route), encoding="utf-8")
                    temp.replace(ROUTE)
                    print("Pinned OpenSSH loopback route established", flush=True)
                    attempts = 0
                    while child.isalive():
                        time.sleep(3)
                else:
                    print("Native tunnel did not receive the inner SSH banner", flush=True)
            finally:
                if child.isalive():
                    child.terminate(force=True)
                if ROUTE.exists() and json.loads(ROUTE.read_bytes()) == route:
                    ROUTE.unlink()
            attempts += 1
            time.sleep(min(5 * attempts, 45))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
