import os
from dataclasses import dataclass

DEFAULT_TARGET_LANG = "zh-TW"

# The languages a translate job can translate out of, in the order it prefers them: the
# **source languages** (GLOSSARY). English first, because an English subtitle is the one
# most titles have and the one the models were measured on, then Japanese, because almost
# every anime title has a Japanese subtitle and no English one at all - 382 Japanese
# against 28 English over one 18-series Bazarr run - so an anime library has nothing to
# translate until Japanese counts as a source.
#
# Nothing here detects anime: a title is translated out of whichever of these languages
# actually sits next to its video, which is the same rule for a live-action show that only
# has a Japanese subtitle.
#
# Simplified Chinese comes last and only counts for a translation into Traditional Chinese
# (`source_langs`): it is there for the title that has nothing else beside its video.
SIMPLIFIED_LANG = "zh-CN"
SOURCE_LANGS = ("en", "ja", SIMPLIFIED_LANG)

# The first source language, which is still what every caller that translates no particular
# file means by "the source": the OpenSubtitles search (English only), a sync job's reference
# subtitle, and the target language the picker refuses.
SOURCE_LANG = SOURCE_LANGS[0]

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


def source_langs(target_lang: str | None = None) -> tuple[str, ...]:
    """The source languages (GLOSSARY) a job translating into `target_lang` may read, in
    preference order.

    `target_lang` is left out, because a subtitle is no source for a translation into its own
    language: a job writing `ja` reads English only, and would otherwise find the `.ja.srt`
    beside the video and ask a model to translate Japanese into Japanese."""
    target = canonical_lang(target_lang or "").lower()
    return tuple(lang for lang in SOURCE_LANGS if lang.lower() != target
                 and (lang != SIMPLIFIED_LANG or target == DEFAULT_TARGET_LANG.lower()))


def _source_suffixes(lang: str) -> tuple[str, ...]:
    """The lower-case endings that name a source subtitle in `lang`. Simplified Chinese is written
    `.zh-CN.srt`, `.zh-Hans.srt` or `.chs.srt` depending on the tool; `.zh.srt` and `.chi.srt` do
    not say which Chinese they are, so no name rule reads them."""
    spellings = stream_lang_spellings(lang) if lang == SIMPLIFIED_LANG else (lang,)
    return tuple(subtitle_suffix(spelling).lower() for spelling in spellings)


def subtitle_source_lang(path: str, langs: tuple[str, ...] = SOURCE_LANGS) -> str | None:
    """Which of `langs` this path's `.<lang>.srt` ending names (any case), or None when it
    names none of them.

    This is what tells a caller the language it must pass to the model, so it answers with the
    language and not with a yes: a prompt built for the wrong source language names English
    over a Japanese subtitle, which is the one thing a translation out of Japanese cannot say."""
    lowered = path.lower()
    for lang in langs:
        if lowered.endswith(_source_suffixes(lang)):
            return lang
    return None


def is_source_subtitle(path: str, langs: tuple[str, ...] = SOURCE_LANGS) -> bool:
    """Whether `path` is a `.<lang>.srt` (any case) in a source language that gets translated.

    `subtitle_source_lang` is the same question answered with the language, which is what a
    caller that goes on to translate the file needs; this is for the callers that only ask
    whether the file is a source at all."""
    return subtitle_source_lang(path, langs) is not None


# The video files whose sidecar subtitle this backend reads and writes.
VIDEO_SUFFIXES = (".mkv", ".mp4")


def is_video_file(path: str) -> bool:
    """Whether `path` is a video file this backend can take a subtitle from."""
    return path.lower().endswith(VIDEO_SUFFIXES)


def strip_source_suffix(path: str, langs: tuple[str, ...] = SOURCE_LANGS) -> str:
    """`Movie.en.srt` -> `Movie`, and `Movie.ja.srt` -> `Movie`: the video's own name under a
    source subtitle, for a path is_source_subtitle accepts.

    Whichever source language the name ends in is the one taken off, so two subtitles of the
    same episode in two languages strip to the same name - which is how `preferred_source_subtitles`
    knows they are the same episode."""
    lang = subtitle_source_lang(path, langs)
    if lang is None:
        raise ValueError(f"{path} is not a subtitle in {' or '.join(langs)}")
    return next(path[:-len(suffix)] for suffix in _source_suffixes(lang)
                if path.lower().endswith(suffix))


def preferred_source_subtitles(names, langs: tuple[str, ...] = SOURCE_LANGS) -> list[str]:
    """One source subtitle per video out of these names, the one whose language comes first
    in `langs`, sorted.

    A folder holding both `S01E01.en.srt` and `S01E01.ja.srt` holds two sources for one episode,
    and `output_subtitle_path` sends both to the same `S01E01.zh-TW.srt`: translating both
    would spend a model on the Japanese only to have it overwrite, or be overwritten by, the
    English. Names that are no source subtitle at all are left out."""
    order = {lang: position for position, lang in enumerate(langs)}
    best: dict[str, tuple[str, str]] = {}
    for name in names:
        lang = subtitle_source_lang(name, langs)
        if lang is None:
            continue
        base = strip_source_suffix(name, langs).lower()
        if base not in best or order[lang] < order[best[base][1]]:
            best[base] = (name, lang)
    return sorted(name for name, _ in best.values())


def sidecar_subtitle_path(video_path: str, lang: str = DEFAULT_TARGET_LANG) -> str:
    """`Video.<lang>.srt` next to the video: the name Jellyfin picks up."""
    return f"{os.path.splitext(video_path)[0]}{subtitle_suffix(lang)}"


def partial_subtitle_path(final_path: str) -> str:
    """The temporary file an extraction or a download writes before it becomes `final_path`.

    Only a complete result is renamed, so an interrupted one never leaves an empty
    `final_path` behind. `is_source_subtitle` and `is_video_file` both refuse it: a partial is
    not a subtitle this backend reads or lists."""
    return f"{final_path}.partial"


def done_subtitle_paths(video_path: str, lang: str = DEFAULT_TARGET_LANG) -> tuple[str, ...]:
    """The sidecars that make a video done for `lang`: the plain `Video.<lang>.srt`, whoever wrote
    it - a translate job, a convert job, Bazarr or a download (ADR 0007).

    One name, where there used to be two. A translate job wrote `Video.(AI).<lang>.srt` and this
    answered for either that or the plain name; the mark is gone from what a job writes, so the
    two have become the same file. It stays a tuple because every caller asks `_first_existing`
    for the first of them that is on disk, and because a later naming may rejoin it."""
    return (sidecar_subtitle_path(video_path, lang),)


def existing_translation_paths(source_sub_path: str, lang: str = DEFAULT_TARGET_LANG) -> tuple[str, ...]:
    """The files whose presence means `source_sub_path` needs no translating into `lang`.

    For a source subtitle (`.en.srt`, `.ja.srt`) that is the plain `<lang>.srt` beside it, which is
    both where the translation goes and what Bazarr or a convert job would have put there
    (done_subtitle_paths): one file now answers for all three, because a translation no longer
    carries a mark of its own (ADR 0007). A source subtitle in any source language strips to the
    video's own name, so a Japanese source is answered by the same file an English one is."""
    return (output_subtitle_path(source_sub_path, lang),)


def output_subtitle_path(source_sub_path: str, lang: str = DEFAULT_TARGET_LANG) -> str:
    """Where the translation of `source_sub_path` is written, and where an
    existing translation is looked for before translating again.

    The plain `<lang>.srt` every other tool writes (ADR 0007).

    Whatever language the source's own name ends with is replaced by the language written, so
    `Movie.en.srt`, `Movie.ja.srt` and `Movie.cht.srt` all write `Movie.<lang>.srt`, and
    `Movie.forced.zh-TW.srt` writes `Movie.forced.<lang>.srt`. Replaced, rather than kept in
    front: a name holding two languages says neither, because `sidecar_reading` refuses to guess
    between them, and `Movie.cht.ja.srt` would be exactly that. The `(AI)` mark used to keep the
    source's part from reading as a language of its own; nothing needs to now.

    A name that ends in no language keeps all of itself and takes the language after it, so
    `Movie.srt` writes `Movie.<lang>.srt` and a subtitle held in another format writes
    `Movie.ass.<lang>.srt`, where the format still says what the translation was made from."""
    if not source_sub_path.endswith(".srt"):
        return f"{source_sub_path}{subtitle_suffix(lang)}"
    stem = source_sub_path[:-len(".srt")]
    head, _, last = stem.rpartition(".")
    return f"{head if head and sidecar_langs(last) else stem}{subtitle_suffix(lang)}"


# What a clean job (GLOSSARY) can open and read as text, and the picture formats it can only name.
TEXT_SUBTITLE_SUFFIXES = (".srt", ".ass", ".ssa", ".vtt")
IMAGE_SUBTITLE_SUFFIXES = (".sup", ".sub")

# What a name says when its subtitle covers only part of the dialogue, so it cannot stand in for
# a full one.
PARTIAL_NAMINGS = frozenset(("forced", "signs", "songs"))


def subtitles_beside(video_path: str, names) -> list[str]:
    """Every subtitle file among `names` - the listing of the video's own folder - that belongs to
    this video, in any language or format, as full paths.

    A name belongs to the video with the longest matching stem: beside `Movie.mkv` and
    `Movie.Extended.mkv`, `Movie.Extended.ru.srt` starts with both names and is the second one's.
    A clean job removes files, so it must never claim another video's."""
    folder, video = os.path.split(video_path)
    stem = os.path.splitext(video)[0]
    names = list(names)
    longer = tuple(f"{other}." for other, ext in map(os.path.splitext, names)
                   if other.startswith(f"{stem}.")
                   and ext.lower() in (*VIDEO_SUFFIXES, ".avi", ".m4v", ".ts", ".webm", ".mov", ".wmv"))
    return [os.path.join(folder, name) for name in sorted(names)
            if name.startswith(f"{stem}.")
            and name.lower().endswith(TEXT_SUBTITLE_SUFFIXES + IMAGE_SUBTITLE_SUFFIXES)
            and not (longer and name.startswith(longer))]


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


def stream_lang_spellings(lang: str) -> frozenset[str]:
    """The language-tag spellings that name exactly this language, read off the same alias
    table a sidecar's name is read through: `en` -> {"en", "eng"}, `ja` -> {"ja", "jpn", "jp"}.

    An embedded subtitle track (GLOSSARY) carries its language as whatever two- or three-letter
    tag the muxer wrote, so the track a translate job extracts cannot be found by comparing the
    tag to a LANGUAGES code. A spelling that names two codes is left out: `chi` says "Chinese"
    and no more, and no source language is reached by guesswork."""
    return frozenset(spelling for spelling, codes in SIDECAR_LANG_ALIASES.items()
                     if codes == (lang,))


def sidecar_langs(spelling: str | None) -> tuple[str, ...]:
    """The LANGUAGES codes this sidecar spelling can name: one when the spelling
    says which language it is, two when it cannot tell Traditional from Simplified
    Chinese, and none when no alias recognises it at all."""
    return SIDECAR_LANG_ALIASES.get((spelling or "").lower(), ())


# The three words every listing shows beside a naming: the Benchmark tab's sides of a pair, one
# listed sidecar's subtitle reading (GLOSSARY), and the subtitle entries in a title's panel. One
# definition, so no two of these can drift into two vocabularies for the same naming.
NAMING_MATCHED = "matched"
NAMING_AMBIGUOUS = "ambiguous"
NAMING_UNRECOGNISED = "unrecognised"


def _status_of(langs: tuple[str, ...]) -> str:
    """matched for one language, ambiguous for the two Chinese codes a spelling cannot tell apart.

    Takes the codes a lookup already answered, so it is never called with none."""
    return NAMING_MATCHED if len(langs) == 1 else NAMING_AMBIGUOUS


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
        return NAMING_UNRECOGNISED
    return _status_of(langs)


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


# The one subtitle format a naming can put where this service writes `<source>.<lang>.srt`: the
# name it writes for the translation of a subtitle held in that format, so `Movie.ass.ja.srt` is
# the Japanese of `Movie.ass` and the part before the language says what the translation was made
# from. `forced`, `hi` and `sdh`, which Bazarr writes beside a language, name no format at all and
# stay a naming marker.
#
# Nothing reads this now that provenance comes from the `translations` table rather than from the
# name (ADR 0007). It is kept because it is the one shape a naming gives a format, and the next
# reader of a name will want it named rather than rediscovered.
SUBTITLE_SOURCE_FORMATS = frozenset(("ass",))


@dataclass(frozen=True)
class SubtitleReading:
    """What a listed sidecar's (GLOSSARY) name says, read for display only.

    naming is the naming as this file spells it, `.cht.srt`, or None when the path is not a
    naming of this video at all, or carries nothing between the video's name and `.srt` -
    `Movie.srt`, the video's own name with no language in it.
    status is one of NAMING_MATCHED / NAMING_AMBIGUOUS / NAMING_UNRECOGNISED; a page names this
    field `naming_status`, because `status` names the badge.
    langs holds one code when the name says which language it is, two when it can only say
    "Chinese", and none when nothing here recognises it.
    marker is what the naming carries beside its language - Bazarr writes `forced`, `hi` and
    `sdh`, and a format this service translates out of - shown as the free text it is and never
    resolved to a language.
    ai is true when this service wrote the file. `sidecar_reading` never sets it, because a name
    no longer says who wrote a subtitle (ADR 0007); whoever builds a page looks the path up in the
    `translations` table and replaces the field. It is kept on the reading so that a page still
    takes one object per sidecar, and so the claim it makes is now the true one: the service wrote
    this file, rather than the file is named the way the service names one.
    """
    naming: str | None
    status: str
    langs: tuple[str, ...]
    marker: str | None
    ai: bool


def _naming_parts(spelling: str | None) -> tuple[str, ...]:
    """This sidecar's naming as its parts.

    A naming is what the file's name puts between the video's name and `.srt`, spelled as the file
    spells it: `Movie.cht.srt` is the one part `cht`, and `Movie.forced.zh-TW.srt` the parts
    `forced` and `zh-TW`. `sidecar_spelling` reads it, and names none for a file whose name does
    not begin with the video's own name followed by a dot - a sidecar a media server listed from
    another title's folder, say, which is not this title's file however much it looks like one.

    This used to answer a second thing: whether the name carried the `(AI)` mark a translate job
    wrote into it. Nothing in a name says that any more (ADR 0007), so only the parts are left.
    """
    return tuple(spelling.split(".")) if spelling is not None else ()


def sidecar_reading(video_path: str | None, sidecar_path: str) -> SubtitleReading:
    """What this listed sidecar's (GLOSSARY) name says, for a page that only shows it.

    This is the display-only reading. The alias lookup every job reads - `sidecar_langs`,
    `sidecar_script` and `convert_source` - is untouched by it, so a name recognised here is no
    more recognised to a benchmark run looking for a reference subtitle or to a convert job
    looking for its source than it was before. Nothing here opens a file or reads a stream's
    language tag: only the name is read.

    A video_path of None is a title no path map rule reaches: there is no video name here to read a
    naming off, so the reading says nothing about the name and the panel still lists the file by its
    filename alone.
    """
    if video_path is None:
        return SubtitleReading(None, NAMING_UNRECOGNISED, (), None, False)
    spelling = sidecar_spelling(video_path, sidecar_path)
    # `Movie.srt` carries an empty spelling: the video's own name, and nothing between it and `.srt`.
    # Showing `..srt` would name a naming this file does not have, so this shows none.
    naming = subtitle_suffix(spelling) if spelling else None
    parts = _naming_parts(spelling)

    # Each part of the naming on its own, through the ordinary alias table: the lookup a job
    # already reads. Bazarr writes `forced`, `hi` and `sdh` on either side of the language, so one
    # part naming a language is what the file is, and every other part of it is shown beside it.
    named = [sidecar_langs(part) for part in parts]
    resolving = [langs for langs in named if langs]

    # Where two parts each name a language, nothing is guessed: `Movie.ja.cht.srt` names Japanese
    # and Chinese in one name, and `Movie.ass.ja.cht.srt` puts those two beside a format, so
    # reading the format first would claim a language as well as this service's own hand. Where no
    # part names a language - `Movie.ass.srt`, `Movie.forced.srt`, or a path that is no naming of
    # this video at all - this says nothing either.
    if len(resolving) != 1:
        return SubtitleReading(naming, NAMING_UNRECOGNISED, (), None, False)

    langs = resolving[0]
    aside = [part for part, part_langs in zip(parts, named, strict=True) if not part_langs]
    marker = ".".join(word for word in aside if word) or None

    # `ai` is not read here. A name no longer says who wrote the file (ADR 0007): the service
    # keeps that in its own table, and whoever builds a page merges it in by path. A reading left
    # to itself claims nothing about provenance, which is the honest answer from a name alone.
    return SubtitleReading(naming, _status_of(langs), langs, marker, False)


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
