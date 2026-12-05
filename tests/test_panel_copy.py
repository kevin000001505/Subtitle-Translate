"""What one click on a card leaves standing in that title's panel (#85).

Seam (#85): `frontend/app.js` run under node by tests/frontend/panel_check.js. The harness builds the
real panel from the answers `GET /library/{server}` and `GET /library/{server}/shows/{show_id}` give for
the shared fixture's titles, clicks the card, and prints the words the panel is left holding and the
state of every checkbox in it. A test names those words, or a checkbox's state, and never a function's
return value.

The entries the harness hands the panel are written out by hand from the same fixtures #80, #81, #82 and
#84 pin, and tests/test_unreachable_title_panel.py pins that the two pages really answer those fields,
so what the panel draws here is what the backend really sends.

Whether a browser lets an operator drag those words out, and how they look, has no seam here and is
covered by QA, as #85's Seams say. What this seam can pin is that the words are standing in the panel
after the click, and that the toast - which is gone in four seconds - was left empty.
"""
import os
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECK = os.path.join(ROOT, "tests", "frontend", "panel_check.js")


def panel(scenario: str) -> list:
    """One click on one card: the transcript of the card's own controls, of the panel it left open, and
    of the toast node, each under its own `# ` heading."""
    result = subprocess.run(["node", CHECK, scenario], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def section(view: list, name: str) -> list:
    """One section of the transcript on its own. The harness prints `# card <scenario>`, `# panel`,
    `# toast <words>` and, for the one scenario that clicks twice, `# panel before`, each followed by its
    own lines."""
    out, inside = [], False
    for line in view:
        if line.startswith("# "):
            if inside:
                break
            heading = line[2:]
            inside = heading == name
            continue
        if inside:
            out.append(line)
    return out


def words(lines: list) -> list:
    """The words in these transcript lines, in the order they are shown."""
    return [line[len("text "):].lstrip() for line in lines if line.startswith("text ")]


def panel_words(view: list) -> list:
    return words(section(view, "panel"))


def controls(view: list, kind: str) -> list:
    """The state of every control of one kind in one section: a checkbox, or a button. `disabled` is the
    app refusing to select, which is how #85 keeps an explanation from becoming a way to queue work."""
    return [line for line in view if line.startswith(f"{kind} ")]


def test_clicking_an_unmapped_card_leaves_the_path_and_the_setting_in_its_panel():
    """Criteria 1 and 2: Jellyfin reports Elsewhere at /data/JellyBridge/Elsewhere.mkv and no rule in
    JELLYFIN_PATH_MAP covers it. Clicking that card now leaves three lines standing in its panel - why
    the file is out of reach, the path as the media server gave it, and the setting to add it to - and
    puts nothing in the toast, which is gone in four seconds and cannot be copied out of."""
    view = panel("unmapped-movie")

    assert panel_words(view)[:3] == [
        "Path not mapped",                                                     # the badge the card already showed
        "This title's file is outside JELLYFIN_PATH_MAP, so this app cannot read its subtitle files.",
        "/data/JellyBridge/Elsewhere.mkv",
    ]
    assert "Add that path to JELLYFIN_PATH_MAP in .env and reload the library." in panel_words(view)
    assert "# toast (empty)" in view


def test_an_unreachable_titles_panel_still_lists_the_tracks_inside_its_video():
    """Criteria 3 and 5: Jellyfin reported one Subtitle stream inside Elsewhere's video, and no rule
    reaches that video's path. The panel says this app cannot read the title's subtitle *files*, and
    still lists the track, named by the stream the server probed it at. Nowhere does it say the title
    has no subtitles, because it does not."""
    view = panel("unmapped-movie")

    assert "1 subtitle track inside the video" in panel_words(view)
    assert "Stream #1 (hdmv_pgs_subtitle)" in panel_words(view)   # named by the stream the server probed
    assert "inside the video" in panel_words(view)           # this row is a track, not a file
    assert "image subtitle" in panel_words(view)             # the server's own reading of that codec
    assert "no subtitles" not in " ".join(panel_words(view))


def test_clicking_a_card_whose_title_has_no_file_at_all_says_so():
    """Criterion 4: Jellyfin lists this movie with no path at all, so there is nothing to map and
    nothing to open. Its panel says so, and says what it lists - nothing, of either kind - instead of
    leaving an empty list to be read either way. The toast stays empty."""
    view = panel("movie-with-no-file")

    assert "This title has no file at all: the media server lists it with no path." in panel_words(view)
    assert "no subtitle file beside it, and no subtitle track inside the video" in panel_words(view)
    assert "# toast (empty)" in view


def test_a_movies_panel_lists_the_file_beside_it_and_the_track_inside_its_video():
    """Criteria 3 and 5, the reachable case: Arrival has one `.en.srt` Jellyfin listed beside the video
    and one Subtitle stream inside it. The panel counts both, lists both, and marks which row is a file
    this app could overwrite and which row lives inside the video.

    It then says what a badge counts, because the same panel shows a `missing` badge beside a Chinese
    track the badge does not count: without that line the two claims read as a bug (#77 story 21)."""
    view = panel("reachable-movie")

    assert "1 subtitle file · 1 subtitle track inside the video" in panel_words(view)
    assert "Arrival.en.srt" in panel_words(view)
    assert "file" in panel_words(view)
    assert "Stream #2 (subrip)" in panel_words(view)
    assert "inside the video" in panel_words(view)
    assert "The badge counts only the (AI).zh-TW.srt this app writes and a plain zh-TW.srt." in panel_words(view)


def test_a_panel_shows_the_word_bazarr_put_beside_a_language_and_the_names_this_app_wrote():
    """#82 read in the panel this merge puts a title's subtitles in. A library whose names Bazarr
    wrote, and whose names this app's own translate jobs wrote, reads as languages instead of as rows
    that say nothing.

    `forced` shows as the word the name puts beside its language, and the row still says which
    language the file is. The name a translate job wrote for a subtitle that named no language carries
    no naming of the video - it begins with `(AI)`, not with `Arrival.` - so the row says that, and the
    file is still read as Traditional Chinese and marked as a name this app writes."""
    view = panel("names-bazarr-and-this-app-wrote")
    rows = panel_words(view)

    assert "Arrival.forced.zh-TW.srt" in rows
    assert ".forced.zh-TW.srt" in rows and "forced" in rows      # the word, shown as what it is
    assert rows.count("zh-TW") == 2, rows                        # both files read as one language
    assert "Arrival(AI).zh-TW.srt" in rows
    assert "no naming of this title" in rows                     # the name is not a naming of the video
    assert "named like this app's own translation" in rows
    assert "no alias recognises this naming" not in rows         # neither name reads as nothing
    assert "# toast (empty)" in view


def test_a_panel_says_no_subtitle_of_a_title_is_a_track_when_none_of_them_is():
    """Criterion 5: the words a panel uses for a title that has nothing are the same shape as the words
    it uses for a title that has something, so an empty list reads as "nothing" - and a title whose only
    subtitle is inside its video is never described with them."""
    empty, with_a_track = panel_words(panel("movie-with-no-file")), panel_words(panel("unmapped-movie"))

    assert "no subtitle file beside it, and no subtitle track inside the video" in empty
    assert "no subtitle file beside it, and no subtitle track inside the video" not in with_a_track
    assert "no subtitles" not in " ".join(with_a_track)


def test_an_unreachable_title_is_still_no_way_to_select_anything():
    """Criterion 6: the panel explains an unreachable title, and nothing on its card or in that panel
    can be selected. Explaining a title is not selecting it, and nothing here queues work."""
    view = panel("unmapped-card-tick-box")

    assert controls(view, "tick") == ["tick disabled=true"]
    assert "# toast (empty)" in view

    movie = panel("unmapped-movie")
    assert controls(section(movie, "panel"), "input") == ["input disabled=true checked=false"]
    assert "# toast (empty)" in movie


def test_a_movies_panel_answers_the_same_thing_its_card_does_after_a_job_finished():
    """Not one of #85's criteria, but a consequence of putting a movie's subtitle entries in its panel:
    the panel stays open while a job runs, and when the job finishes the card it came from is redrawn
    from the reloaded library. A panel that lists entries has to be redrawn with them, or it goes on
    saying `missing` and one file while its own card says `done` and two."""
    view = panel("panel-redrawn-after-a-job")

    assert panel_words(view)[0] == "Done"                      # the badge the panel repeats from the card
    assert "2 subtitle files · 1 subtitle track inside the video" in panel_words(view)
    assert "Arrival.zh-TW.srt" in panel_words(view)             # the file the finished job wrote


def test_a_show_whose_every_episode_is_unreachable_explains_itself_and_offers_nothing_to_select():
    """Criterion 7 with criterion 6: Severance with every episode's file gone. Clicking its card opens
    the panel - it no longer flashes a toast - and the panel names the reason for the whole show, in the
    same words a movie panel uses. Every checkbox in it stays disabled: the whole show, both seasons and
    every episode, so an operator still cannot select or queue any of it."""
    view = panel("show-with-no-reachable-episode")

    assert "No episode of this show has a file at all: the media server lists them with no path." in panel_words(view)
    assert "# toast (empty)" in view
    checkboxes = controls(section(view, "panel"), "input")
    assert len(checkboxes) == 6, checkboxes        # one per show, season and episode the panel lists
    assert all("disabled=true" in line for line in checkboxes), checkboxes


def test_an_unreachable_episode_explains_itself_in_its_show_panel():
    """Criterion 7 with criteria 1 and 3: The Expanse's only episode sits outside JELLYFIN_PATH_MAP and
    Jellyfin reports a Subtitle stream inside it. Clicking the show's card opens its panel and says no
    episode of the show is reachable, and the episode row carries a control that opens the rest - this
    episode's own server path, the setting that does not cover it, and the track inside its video.

    That control is a button with aria-expanded, so it is reachable by keyboard as by pointer, and it is
    not a checkbox: opening an explanation selects nothing."""
    view = panel("show-with-an-unreachable-episode-explained")
    opened, before = section(view, "panel"), section(view, "panel before")

    assert ("No episode of this show has a file this app can reach: no rule in JELLYFIN_PATH_MAP covers "
            "these paths.") in words(before)

    toggles = [line for line in before if line.startswith("button ") and "aria-expanded" in line]
    assert len(toggles) == 1, before
    assert "disabled=false" in toggles[0] and "aria-expanded=false" in toggles[0], toggles[0]

    explained = words(opened)
    assert ("This episode's file is outside JELLYFIN_PATH_MAP, so this app cannot read its subtitle "
            "files.") in explained
    assert "/data/JellyBridge/Discover/The Expanse (2015)/S01E01.mkv" in explained
    assert "Add that path to JELLYFIN_PATH_MAP in .env and reload the library." in explained
    assert "Stream #2 (subrip)" in explained                # the track inside that episode's video
    assert "inside the video" in explained
    assert "no subtitles" not in " ".join(explained)
    assert "aria-expanded=true" in [line for line in opened if line.startswith("button ")][0], opened

    assert "# toast (empty)" in view
