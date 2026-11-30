"""Benchmark material: the titles a benchmark run could score, and how they were found.

Candidate discovery answers from what the media server already listed - an item's
listed sidecars (GLOSSARY) - and opens no file, so the Benchmark tab can never hang
on a stalled media folder. Registration, which does read files, is a separate and
explicitly operator-driven step.
"""
from subtitle_files import sidecar_langs, sidecar_spelling, subtitle_suffix


def candidates(titles, episodes_by_show, source_lang: str, target_lang: str) -> list[dict]:
    """Every title holding a listed sidecar in both languages, each as the tab shows it."""
    found = (_candidate(item, source_lang, target_lang, **shown)
             for item, shown in _offerable(titles, episodes_by_show))
    return [entry for entry in found if entry]


def _offerable(titles, episodes_by_show):
    """Every item the tab could offer, each with what the tab names it by.

    A movie is one item. Each episode of a show is its own: a show is not one piece
    of dialogue, and a rolled-up card would hide which of its episodes hold a pair."""
    for title in titles:
        if title.kind == "movie":
            yield title, {"kind": "movie", "name": title.name}
        else:
            for episode in episodes_by_show.get(title.id, []):
                yield episode, {"kind": "episode", "name": episode.name, "show": title.name,
                                "season": episode.season, "number": episode.number}


def _candidate(item, source_lang: str, target_lang: str, **shown) -> dict | None:
    """This item as the tab shows it, or None when it holds no pair.

    An item with no video file is nobody's material, whatever the server lists
    beside it: a benchmark scores the dialogue of a file."""
    if not item.path:
        return None
    spellings = sorted(filter(None, (sidecar_spelling(item.path, path)
                                     for path in item.subtitle_paths)))
    source = _side(spellings, source_lang)
    target = _side(spellings, target_lang) or _unrecognised(spellings)
    if source is None or target is None:
        return None
    return {"id": item.id, **shown, "source": source, "target": target}


def _side(spellings: list[str], lang: str) -> dict | None:
    """One side of a pair, as the tab shows it: the naming that matched this
    language, or None when none of these sidecars can be that language.

    The naming is read back out of the spelling that matched, never assumed from
    the language asked for, because that is the whole point of reporting it."""
    matches = [(len(sidecar_langs(spelling)), spelling) for spelling in spellings
               if lang in sidecar_langs(spelling)]
    if not matches:
        return None
    # A spelling that names one language is read ahead of one that names two, so a
    # library part way through a rename is reported by the naming a run would read.
    count, spelling = min(matches)
    return {"naming": subtitle_suffix(spelling), "status": "matched" if count == 1 else "ambiguous"}


def _unrecognised(spellings: list[str]) -> dict | None:
    """The first sidecar here that no alias recognises, as the target side.

    A naming the aliases do not know is far more likely to be the reference the
    operator means than a reason to say the library holds nothing: an empty list
    would have them conclude they have no benchmark material when they have plenty.
    So it is offered, named, and marked for them to judge."""
    unknown = [spelling for spelling in spellings if not sidecar_langs(spelling)]
    if not unknown:
        return None
    return {"naming": subtitle_suffix(unknown[0]), "status": "unrecognised"}
