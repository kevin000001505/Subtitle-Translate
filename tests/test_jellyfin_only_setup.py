"""The setup an operator reads names one media server: Jellyfin.

Parent spec #33, user stories 19 and 22. These are the files an operator reads
to bring the stack up, plus the message the web UI shows when no media server is
configured. They are read as text, the way tests/test_packaging.py reads the
compose file: they check what the operator has to read, not how the backend uses
the values.
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The files an operator reads to set the stack up, and what those files run.
SETUP_FILES = ("docker-compose.yml", "docker-compose.override.yml", "Dockerfile",
               ".env.example", "README.md", "GLOSSARY.md",
               "frontend/app.js", "frontend/index.html", "frontend/nginx.conf")

# "plex" as a name of its own: catches PLEX_URL and X-Plex-Token, but not a word
# such as "complex".
PLEX_AS_A_NAME = re.compile(r"(?<![a-z])plex", re.IGNORECASE)


def read(*parts):
    with open(os.path.join(ROOT, *parts)) as handle:
        return handle.read()


def section(path, heading):
    """One section of a text file: from its heading line to the next same-level
    heading, or the end of the file."""
    m = re.search(rf"^{heading}[^\n]*\n((?:.|\n)*?)(?=^# -+ |^## |\Z)", read(path), re.M)
    assert m, f"{path} has no section {heading!r}"
    return m.group(0)


def compose_backend_environment():
    """The environment block of the backend service in docker-compose.yml."""
    m = re.search(r"^  backend:\n(?:    .*\n)*?    environment:\n((?:      .*\n)+)",
                  read("docker-compose.yml"), re.M)
    assert m, "docker-compose.yml has no backend environment block"
    return m.group(1)


def web_ui_no_server_messages():
    """Every message the web UI shows that says something is not configured."""
    return [m for m in re.findall(r"'([^']*[Mm]edia server[^']*)'", read("frontend", "app.js"))
            if "configured" in m]


def glossary_entry(term):
    """One GLOSSARY.md entry, by its bold term."""
    for block in read("GLOSSARY.md").split("\n\n"):
        if block.startswith(f"**{term}**"):
            return block
    raise AssertionError(f"GLOSSARY.md has no **{term}** entry")


def test_no_setup_file_names_plex():
    for name in SETUP_FILES:
        assert not PLEX_AS_A_NAME.search(read(name)), name


def test_compose_passes_only_the_jellyfin_media_server_variables():
    variables = set(re.findall(r"- ([A-Z_]+)=", compose_backend_environment()))
    assert {"JELLYFIN_URL", "JELLYFIN_API_KEY", "JELLYFIN_PATH_MAP"} <= variables
    assert not [v for v in variables if "PLEX" in v], variables


def test_env_example_configures_one_media_server():
    servers = section(".env.example", r"# -+ Media servers?")
    # The heading names the one server.
    assert re.search(r"^# -+ Media servers?[^\n]*Jellyfin", servers, re.M), servers.splitlines()[0]
    # Only Jellyfin is configurable there.
    assert re.findall(r"^[A-Z_]+=", servers, re.M) == ["JELLYFIN_URL=", "JELLYFIN_API_KEY=",
                                                       "JELLYFIN_PATH_MAP="], servers
    # The path-map wording names the one map, not a map per server.
    assert set(re.findall(r"\w*PATH_MAP", servers)) == {"JELLYFIN_PATH_MAP"}, servers
    # No wording offers a choice between servers.
    assert not re.search(r"\b(both|either)\b", servers, re.I), servers


def test_readme_names_jellyfin_in_its_intro_and_setup_steps():
    intro = read("README.md").split("\n\n")[1]
    assert re.search(r"\bJellyfin\b", intro), intro
    assert not PLEX_AS_A_NAME.search(intro), intro
    assert re.search(r"\bJellyfin\b", section("README.md", "## Setup")), section("README.md", "## Setup")[:200]


def test_glossary_media_library_names_jellyfin_virtual_folders():
    entry = glossary_entry("Media library")
    assert "virtual folder" in entry, entry
    assert not PLEX_AS_A_NAME.search(entry), entry


def test_the_web_ui_names_jellyfin_url_when_no_media_server_is_configured():
    messages = web_ui_no_server_messages()
    assert messages, "the web UI has no no-media-server-configured message"
    for message in messages:
        assert re.search(r"\bJELLYFIN_URL\b", message), message
        # No other configuration variable: the message names exactly one.
        assert re.findall(r"\b[A-Z_]+_URL\b", message) == ["JELLYFIN_URL"], message
