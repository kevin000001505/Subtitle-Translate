import os
from dataclasses import dataclass

DEFAULT_TARGET_LANG = "zh-TW"
SOURCE_LANG = "en"

# The target languages the picker offers, default first.
LANGUAGES = {
    "zh-TW": "Traditional Chinese (Taiwan)",
    "zh-CN": "Simplified Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "en": "English",
}


def language_name(code: str) -> str:
    return LANGUAGES.get(code, code)


def canonical_lang(code: str) -> str:
    """BCP-47 casing, so "zh-tw" and "ZH-TW" name the same file as "zh-TW":
    language lower case, 4-letter script title case, 2-letter region upper case."""
    language, *subtags = code.split("-")
    cased = [language.lower()]
    for tag in subtags:
        if len(tag) == 4 and tag.isalpha():
            cased.append(tag.title())
        elif len(tag) == 2 and tag.isalpha():
            cased.append(tag.upper())
        else:
            cased.append(tag.lower())
    return "-".join(cased)


def subtitle_suffix(lang: str) -> str:
    """The `.<lang>.srt` ending that marks a subtitle's language."""
    return f".{lang}.srt"


def is_source_subtitle(path: str) -> bool:
    """Whether `path` is the English `.en.srt` (any case) that gets translated."""
    return path.lower().endswith(subtitle_suffix(SOURCE_LANG))


# The video files whose sidecar subtitle this backend reads and writes.
VIDEO_SUFFIXES = (".mkv", ".mp4")


def is_video_file(path: str) -> bool:
    """Whether `path` is a video file this backend can take a subtitle from."""
    return path.lower().endswith(VIDEO_SUFFIXES)


def strip_source_suffix(path: str) -> str:
    """`Movie.en.srt` -> `Movie`, for a path is_source_subtitle accepts."""
    return path[:-len(subtitle_suffix(SOURCE_LANG))]


def sidecar_subtitle_path(video_path: str, lang: str = DEFAULT_TARGET_LANG) -> str:
    """`Video.<lang>.srt` next to the video: the name Jellyfin picks up."""
    return f"{os.path.splitext(video_path)[0]}{subtitle_suffix(lang)}"


def partial_subtitle_path(final_path: str) -> str:
    """The temporary file an extraction or a download writes before it becomes `final_path`.

    Only a complete result is renamed, so an interrupted one never leaves an empty
    `final_path` behind. `is_source_subtitle` and `is_video_file` both refuse it: a partial is
    not a subtitle this backend reads or lists."""
    return f"{final_path}.partial"


def output_subtitle_path(source_sub_path: str, lang: str = DEFAULT_TARGET_LANG) -> str:
    """Where the translation of `source_sub_path` is written, and where an
    existing translation is looked for before translating again."""
    if is_source_subtitle(source_sub_path):
        return f"{strip_source_suffix(source_sub_path)}{subtitle_suffix(lang)}"
    if source_sub_path.endswith(".srt"):
        return f"{source_sub_path[:-len('.srt')]}(AI){subtitle_suffix(lang)}"
    return f"{source_sub_path}{subtitle_suffix(lang)}"


def sidecar_spelling(video_path: str, sidecar_path: str) -> str | None:
    """`Arrival.cht.srt` next to `Arrival.mkv` -> `cht`: whatever this file's name
    puts between the video's name and `.srt`, exactly as the file spells it.

    A library filled by Bazarr, by hand and by other tools over years spells the
    same language several ways, and only the path says which subtitle a listed
    sidecar (GLOSSARY) is, so this is where every such question starts. Anything
    the name carries beside the language - Bazarr writes `forced`, `hi` and `sdh` -
    stays part of the spelling, so it reaches whoever asks instead of disappearing
    here: a forced subtitle covers only foreign dialogue and is nobody's reference.

    None when the path is not a `.srt` named after this video: a subtitle in a
    `Subs` folder, and an `.ass` beside the video, are not namings of it."""
    stem = os.path.splitext(video_path)[0]
    if not sidecar_path.startswith(f"{stem}.") or not sidecar_path.lower().endswith(".srt"):
        return None
    return sidecar_path[len(stem) + 1:-len(".srt")]


def sidecar_named(video_path: str, naming: str) -> str:
    """`Arrival.mkv` and `.cht.srt` -> `Arrival.cht.srt`: the file a naming names.

    The inverse of `sidecar_spelling`, and the only way back from a naming an
    operator was shown to the file it was read from: a benchmark test case stores
    the naming it matched, never a path a caller handed it."""
    return f"{os.path.splitext(video_path)[0]}{naming}"


# The spellings a real library uses for a sidecar's language, each mapped onto the
# LANGUAGES codes it can mean. A library filled by Bazarr, by OpenSubtitles, by hand
# and by other tools over years holds several spellings of the same language, and only
# the path says which subtitle a listed sidecar (GLOSSARY) is, so a spelling is all
# there is to go on.
#
# A spelling that names two codes cannot be resolved by this table and must not be
# resolved by guesswork: `zh`, `chi` and `zho` say "Chinese" and no more, and scoring
# Traditional output against a Simplified reference looks exactly like a bad model.
SIDECAR_LANG_ALIASES = {
    "en": ("en",), "eng": ("en",),
    "ja": ("ja",), "jpn": ("ja",), "jp": ("ja",),
    "ko": ("ko",), "kor": ("ko",),
    "zh-tw": ("zh-TW",), "zh-hant": ("zh-TW",), "zh-hk": ("zh-TW",), "cht": ("zh-TW",),
    "zh-cn": ("zh-CN",), "zh-hans": ("zh-CN",), "chs": ("zh-CN",),
    "zh": ("zh-TW", "zh-CN"), "chi": ("zh-TW", "zh-CN"), "zho": ("zh-TW", "zh-CN"),
}


def sidecar_langs(spelling: str | None) -> tuple[str, ...]:
    """The LANGUAGES codes this sidecar spelling can name: one when the spelling
    says which language it is, two when it cannot tell Traditional from Simplified
    Chinese, and none when no alias recognises it at all."""
    return SIDECAR_LANG_ALIASES.get((spelling or "").lower(), ())


# The three words every listing shows beside a naming: the Benchmark tab's sides of a
# pair, and the subtitle entries in a title's panel. One definition, so the two tabs
# cannot drift into two vocabularies for the same naming.
def naming_status(naming: str | None) -> str:
    """What this naming says about the language its subtitle is written in: `matched`
    when it names one language, `ambiguous` when it names Chinese without saying
    which script - `zh`, `chi` and `zho` - and `unrecognised` when no alias knows it
    at all, a naming that carries nothing beside the video's name included.

    A naming is never read past what it says: scoring Traditional output against a
    Simplified reference looks exactly like a bad model, so an ambiguous naming is
    shown as ambiguous and left to the operator."""
    langs = sidecar_langs(naming)
    if not langs:
        return "unrecognised"
    return "matched" if len(langs) == 1 else "ambiguous"


# Which Chinese script each of this table's Chinese codes is written in. A convert job
# (GLOSSARY) needs the script and not the language, because the script is what decides the
# conversion: a Simplified source has its vocabulary rewritten where a Traditional one is only
# normalised.
SIDECAR_SCRIPTS = {"zh-TW": "traditional", "zh-CN": "simplified"}


def sidecar_script(spelling: str | None) -> str | None:
    """Which Chinese script this sidecar spelling says its file is written in: `traditional`
    for `cht`, `zh-hant`, `zh-hk` and `zh-tw`, `simplified` for `zh-cn`, `zh-hans` and `chs`.

    None when the spelling does not say. Either it is not Chinese at all, or it is one of the
    spellings that name both Chinese codes - `zh`, `chi`, `zho` say "Chinese" and no more - and
    then only the file's own text could tell, which is not read here."""
    langs = sidecar_langs(spelling)
    if len(langs) != 1:
        return None
    return SIDECAR_SCRIPTS.get(langs[0])


@dataclass(frozen=True)
class ConvertSource:
    """The sidecar a convert job reads, as its name alone describes it.

    script is None when the spelling names both Chinese codes: the file is Chinese, and which
    script it holds is not yet known from anything read here."""
    path: str
    spelling: str
    script: str | None


def convert_source(video_path: str, sidecar_paths, lang: str = DEFAULT_TARGET_LANG) -> ConvertSource | None:
    """The Chinese sidecar beside this video that a convert job reads, or None when none of
    these listed sidecars (GLOSSARY) is Chinese at all.

    A candidate is a sidecar whose spelling can name a Chinese language, which is why nothing
    else here qualifies: an `.en.srt` names `en`, and a subtitle in a `Subs` folder, an `.ass`
    beside the video and a partial subtitle are not namings of this video at all, so
    `sidecar_spelling` returns None for each of them. The `<lang>.srt` this job writes is never
    its own source.

    Where several candidates sit beside one video, the one whose spelling says which script it
    is wins over one that only says "Chinese", the same precedence benchmark applies to a
    pair's sides and for the same reason: a library part way through a rename should be read by
    the more specific name. Between two that both say, the Traditional one wins, because that
    is the less destructive read - a Traditional source is only normalised, where a Simplified
    one has its wording rewritten."""
    target = sidecar_subtitle_path(video_path, lang)
    candidates = []
    for path in sidecar_paths:
        if path == target:
            continue
        spelling = sidecar_spelling(video_path, path)
        if not set(sidecar_langs(spelling)) & set(SIDECAR_SCRIPTS):
            continue
        script = sidecar_script(spelling)
        candidates.append(((script is None, script != "traditional", path),
                           ConvertSource(path, spelling, script)))
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: candidate[0])[1]
