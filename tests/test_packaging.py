import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def local_modules():
    source = open(os.path.join(ROOT, "main.py")).read()
    imported = set(re.findall(r"^(?:from|import) (\w+)", source, re.M))
    return {m for m in imported if os.path.exists(os.path.join(ROOT, f"{m}.py"))} | {"main"}


def test_the_image_copies_every_backend_module():
    copy_line = next(l for l in open(os.path.join(ROOT, "Dockerfile")) if l.startswith("COPY"))
    assert local_modules() <= set(re.findall(r"(\w+)\.py", copy_line))


def test_the_dev_override_mounts_every_backend_module():
    override = open(os.path.join(ROOT, "docker-compose.override.yml")).read()
    assert local_modules() <= set(re.findall(r"\./(\w+)\.py:", override))


def compose_section(name):
    compose = open(os.path.join(ROOT, "docker-compose.yml")).read()
    m = re.search(rf"^  {name}:\n((?:^    .*$\n?)+)", compose, re.M)
    return m.group(1) if m else ""


def test_the_opensubtitles_account_reaches_the_backend_from_the_env_file():
    """OpenSubtitles is optional: every entry is empty by default, so a stack with no account keeps
    extracting, and filling in the three lines of .env turns the download on."""
    backend = compose_section("backend")
    env_example = open(os.path.join(ROOT, ".env.example")).read()
    for name in ("OPENSUBTITLES_API_KEY", "OPENSUBTITLES_USERNAME", "OPENSUBTITLES_PASSWORD"):
        assert f"- {name}=${{{name}:-}}" in backend, f"{name} never reaches the backend"
        assert f"\n{name}=" in env_example, f"{name} is missing from .env.example"


def test_the_compose_wires_the_webroot_check_and_restart_policies():
    frontend = compose_section("frontend")
    backend = compose_section("backend")
    assert "restart: unless-stopped" in backend
    assert "restart: unless-stopped" in frontend

    # The check script is mounted read-only at a path outside the web root,
    # so nginx never executes a file it serves. (The ./frontend web root
    # mount still exposes the script itself as a static file: see README.)
    mount = re.search(r"^\s*- \./frontend/check-webroot\.sh:([\w./-]+):ro\s*$", frontend, re.M)
    assert mount and not mount.group(1).startswith("/usr/share/nginx/html")

    # The check-then-start program must be one shell string passed to
    # `sh -c` as a YAML list: compose v5+ drops shell operators from
    # scalar commands, so a scalar `command: ... && ...` would run the
    # check and silently never start nginx.
    m = re.search(r"^\s*command:\s*\n((?:\s+- .+\n)+)", frontend, re.M)
    assert m, "frontend command must be a YAML list so the shell survives compose"
    items = [line.strip()[2:] for line in m.group(1).splitlines()]
    assert items[:2] == ["sh", "-c"]
    # The program runs the check first, then starts nginx in the foreground
    # through the official entrypoint, so its configuration hooks still run.
    program = items[2]
    assert program.index("check-webroot.sh") < program.index("&&") < program.index("nginx")
    assert "docker-entrypoint.sh" in program
    # nginx runs in the foreground, so it stays the container's main process.
    assert "daemon off;" in program
