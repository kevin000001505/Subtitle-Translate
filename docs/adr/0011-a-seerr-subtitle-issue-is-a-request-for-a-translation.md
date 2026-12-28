# A Seerr subtitle issue is a request for a translation

Status: accepted. Extends ADR 0008.

Users ask for media in Seerr and had no way to ask for a subtitle. Seerr has no subtitle request, but it has Subtitle issues, a webhook that reports them, and an API to answer them. `POST /webhooks/seerr` turns a new one into ordinary translate jobs with the origin `seerr`.

- **Matched by Jellyfin id, else by TMDB, TVDB or IMDb id.** A Seerr connected to Jellyfin sends the id this service lists titles by. One connected to Plex has none, so the title is found by the public ids Jellyfin lists for it. The kind must agree, because TMDB numbers movies and shows separately.
- **A secret is required.** Seerr is where people other than the operator reach this service. Without `SEERR_WEBHOOK_SECRET` the endpoint is off. It only ever queues translations.
- **Never overwrites.** An existing subtitle is kept, and the issue stays open with a comment. A user can report a subtitle but not replace one; the operator has Rerun.
- **The issue id lives in the job's `params`.** The reply is worked out from the jobs table when the last job of an issue ends, so it survives a restart, and a rerun answers the same issue. Clearing finished jobs keeps those of an issue that is still running.
- **Only a created issue counts.** Comments, resolutions and reopenings are ignored, so this service's own replies cannot start work.
- **Available requests are opt-in** (`SEERR_TRANSLATE_AVAILABLE`), because that spends model time on titles nobody asked to have translated.
