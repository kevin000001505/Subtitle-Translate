"""Rename the translations written under the `(AI)` naming, and record them (ADR 0007).

A translate job used to write `<video>.(AI).<lang>.srt`. Bazarr never indexed such a file, so the
name is now the plain `<video>.<lang>.srt`, and which files this service wrote is kept in the
`translations` table instead of in the name. Files written before that change are left behind by
both halves of it: they carry a name nothing indexes, and no row describes them.

This walks a media folder, renames each one to the plain name, and writes the row. It is safe to
run twice: a file whose plain name is already taken is left exactly where it is and reported, so
nothing is ever overwritten.

Run it where the backend runs, so the paths it records are the paths the backend will ask about:

    docker exec -i -w /app ai-subtitle-backend-1 python - /media --db /app/data/queue.db \
        < scripts/adopt_ai_named_translations.py

Add --apply to do it; without it, the script only says what it would do. Running it against a
host path instead would record names the backend never uses, and the panel would find none of them.
"""
import argparse
import os
import re
import sys

try:
    import translations
except ImportError:
    # Run from a checkout, where the module sits a directory up. Inside the backend container it
    # is already importable from /app, and there this file may be piped in on stdin - where
    # `__file__` does not exist - so the fallback is only taken when it is needed and possible.
    if "__file__" in globals():
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import translations

# `<anything>.(AI).<lang>.srt`, and the shape written for a source that named no language,
# `<anything>(AI).<lang>.srt`, which Jellyfin never listed at all.
AI_NAMED = re.compile(r"^(?P<stem>.*?)\.?\(AI\)\.(?P<lang>[^.]+)\.srt$", re.IGNORECASE)


def ai_named_files(root):
    """Every `(AI)` file under root, as (path, plain_path, lang), deepest first is not needed -
    a rename never changes a directory's name, so the walk order does not matter."""
    for folder, _, names in os.walk(root):
        for name in sorted(names):
            found = AI_NAMED.match(name)
            if not found:
                continue
            plain = f"{found.group('stem')}.{found.group('lang')}.srt"
            yield os.path.join(folder, name), os.path.join(folder, plain), found.group("lang")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="the media folder to walk")
    parser.add_argument("--db", required=True, help="the service's queue.db")
    parser.add_argument("--apply", action="store_true",
                        help="actually rename and record; without it, only report")
    args = parser.parse_args()

    translations.init(args.db)
    renamed = blocked = 0
    for path, plain, lang in ai_named_files(args.root):
        if os.path.exists(plain):
            # Someone else's subtitle in the same language is already there. Renaming would
            # destroy it, so this one keeps the name it has and a person decides.
            print(f"BLOCKED  {path}\n         {os.path.basename(plain)} is already there")
            blocked += 1
            continue
        print(f"{'RENAME ' if args.apply else 'WOULD  '} {path}\n         -> {os.path.basename(plain)}")
        if args.apply:
            os.rename(path, plain)
            # No source, backend or model: nothing on disk says which of them wrote this file,
            # and a guess in the table would be worse than a gap. What is known is that this
            # service wrote it, which is the question the panel asks.
            translations.record(args.db, path=plain, target_lang=lang,
                                written_at=os.path.getmtime(plain))
        renamed += 1

    print(f"\n{renamed} to rename, {blocked} blocked" if not args.apply
          else f"\n{renamed} renamed and recorded, {blocked} blocked")


if __name__ == "__main__":
    main()
