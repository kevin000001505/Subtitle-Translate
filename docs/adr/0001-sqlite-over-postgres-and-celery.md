# SQLite over Postgres, and no Celery or Redis

Subtitle Translate will keep its job queue, library index and benchmark results in
one SQLite file (`queue_data/queue.db`), worked by a single in-process runner, and
will enable WAL. Today the queue already lives there; the index and benchmark
tables do not exist yet, and nothing sets `journal_mode`, so WAL is work this
decision commits to rather than a property to rely on.

Postgres, Celery and Redis were each considered and rejected: llama-swap
serves one model at a time, so concurrent workers would thrash it swapping models
rather than add throughput, which removes the only reason to run a distributed queue.

## Considered options

- **Celery with Redis**: adds broker, worker and beat containers to provide
  parallelism that would then have to be disabled, and replaces a scheduled task
  that is a few lines inside the existing `lifespan` block. Redis would also need a
  persistence volume to match the durability SQLite already gives: a default
  container with no volume loses the queue on restart, where `jobs.init` currently
  recovers an interrupted job explicitly.
- **Postgres**: adds a container, an async driver, a migration tool, a migration
  path for the existing queue, and a rewrite of every `sqlite3.connect` call site,
  in exchange for concurrent writers and network access that a single-user
  self-hosted deployment does not use. It also ends "copy `queue_data/`" as the
  backup story.
- **SQLite with WAL** (chosen): addresses the one new risk, a daily library scan
  writing while the job runner holds a write, and adds nothing to the deployment.

## Consequences

Serialised execution is load-bearing here, not incidental. A second writer, or a
second inference host, invalidates this decision rather than merely straining it.
Benchmark runs deliberately share the queue with translate jobs, so a large run
makes real translation work wait until it finishes.
