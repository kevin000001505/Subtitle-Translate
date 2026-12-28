import ast
import os
import re
import sys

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


def test_the_opencc_conversion_mode_reaches_the_backend_from_the_env_file():
    """The conversion mode a Simplified source is converted with is read at import, so it has to
    arrive as an environment variable; unset, the compose default is the code default s2twp."""
    backend = compose_section("backend")
    env_example = open(os.path.join(ROOT, ".env.example")).read()
    assert "- OPENCC_SIMPLIFIED_MODE=${OPENCC_SIMPLIFIED_MODE:-s2twp}" in backend, \
        "OPENCC_SIMPLIFIED_MODE never reaches the backend"
    assert "\nOPENCC_SIMPLIFIED_MODE=" in env_example, \
        "OPENCC_SIMPLIFIED_MODE is missing from .env.example"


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


# Which pip package provides each third-party module the backend imports. A module
# that arrives as another package's dependency names that package. Every third-party
# import needs an entry, so adding a dependency is a deliberate act rather than
# something a new `import` line does quietly.
PROVIDED_BY = {
    "fastapi": "fastapi",
    "google": "google-genai",
    "opencc": "opencc-python-reimplemented",
    "pydantic": "fastapi",          # installed as fastapi's own dependency
    "pysubs2": "pysubs2",
    "requests": "requests",
    "sacrebleu": "sacrebleu",       # chrF for the benchmark figures (issue #66)
    "uvicorn": "uvicorn",
}


def third_party_modules():
    """Every module the backend imports that is neither the standard library nor one
    of its own files, found by parsing rather than by a line regex: an import inside
    a `try` is indented and a regex anchored to the line start misses it."""
    found = set()
    for name in sorted(local_modules()):
        tree = ast.parse(open(os.path.join(ROOT, f"{name}.py")).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found - local_modules() - sys.stdlib_module_names


def _requirement(token: str) -> tuple[str, str] | None:
    """A pip requirement as (package, pinned version), the version empty when it is
    not pinned; None when the token names no package."""
    m = re.match(r'"?([A-Za-z0-9][\w.-]*)(?:==([\w.]+))?', token.strip())
    return (m.group(1), m.group(2) or "") if m else None


def image_installs() -> dict:
    """The packages the image installs by name, and the version each is pinned to."""
    found = {}
    for line in open(os.path.join(ROOT, "Dockerfile")):
        if "pip install" not in line:
            continue
        for token in line.split("pip install", 1)[1].split():
            parsed = _requirement(token)
            if parsed:
                found[parsed[0]] = parsed[1]
    return found


def dev_requirements() -> dict:
    """The same, from requirements-dev.txt."""
    return dict(filter(None, (_requirement(line) for line
                              in open(os.path.join(ROOT, "requirements-dev.txt"))
                              if line.strip() and not line.startswith("#"))))


def test_every_dependency_the_backend_imports_is_installed_by_the_image_and_the_dev_env():
    """The image installs its dependencies BY NAME on a pip line of its own - it does
    not read requirements-dev.txt - so a package added only to that file passes the
    whole suite and crashes the container at import. Both are checked here, against
    what the backend actually imports."""
    installed, listed = image_installs(), dev_requirements()
    for module in sorted(third_party_modules()):
        package = PROVIDED_BY.get(module)
        assert package, f"{module} is imported but nothing says which package provides it"
        assert package in installed, f"the Dockerfile never installs {package} (imported as {module})"
        assert package in listed, f"requirements-dev.txt never lists {package} (imported as {module})"


def test_a_dependency_pinned_for_development_is_pinned_the_same_way_in_the_image():
    """A metric that scores one way in the container and another on a developer's
    machine is worse than no metric, and two benchmark runs months apart are only
    comparable if the thing that scored them was the same. So where a version is
    pinned at all, both places pin the same one."""
    installed = image_installs()
    for package, version in dev_requirements().items():
        if version or installed.get(package):
            assert installed.get(package) == version, \
                f"{package} is pinned {version or '(unpinned)'} for development" \
                f" but {installed.get(package) or '(unpinned)'} in the image"


def test_the_seerr_settings_reach_the_backend_from_the_env_file():
    """Empty by default, which leaves the webhook off."""
    backend = compose_section("backend")
    env_example = open(os.path.join(ROOT, ".env.example")).read()
    for name in ("SEERR_WEBHOOK_SECRET", "SEERR_URL", "SEERR_API_KEY", "SEERR_TRANSLATE_AVAILABLE"):
        assert f"- {name}=${{{name}:-" in backend, f"{name} never reaches the backend"
        assert f"\n{name}=" in env_example, f"{name} is missing from .env.example"
