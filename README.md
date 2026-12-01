# API reliability

API reliability settings are in `config/api_reliability.yaml`.

- Rate limiting is shared between factories with the same configuration in one
  process. It is not coordinated across processes.
- Token reservations are estimates, not guaranteed provider token accounting.
  `default_output_tokens` is a fallback reservation, not an output limit.
- Instructor retries invalid structured outputs; the OpenAI SDK retries
  eligible HTTP failures. These separate retry budgets can combine.
- Centralized endpoint timeouts override individual request timeout settings.
  HTTP timeouts are not end-to-end execution deadlines.

## Checkpoints and resume

Both pipelines use local JSONL checkpoints with a versioned JSON manifest:

- Dataset generation: `<generation.output_directory>/<run_id>.jsonl` and
  `<run_id>.manifest.json`.
- Scoring: `<scoring.output_directory>/<run_id>.jsonl`,
  `<run_id>.manifest.json`, and `<run_id>_summary.json`.
- Each run also has a persistent `<run_id>.lock` file. The operating-system
  lock, not the file's existence, indicates an active writer.

For a fresh dataset run, set `generation.run_id` to a new identifier and
`generation.resume: false` in `config/evaluation.yaml`, then run:

```powershell
uv run python -m pipelines.generate_evaluation_dataset --config config/evaluation.yaml
```

To resume, keep the same run ID and set `generation.resume: true`, then run
the same command. Set `generation.concurrency` to a positive worker limit;
`1` retains sequential execution. Concurrency may change between attempts.
On failure, no further samples are scheduled, queued work is cancelled, and
already-running work is allowed to finish and its successes are checkpointed.
A resume retries incomplete samples and skips successful ones.

The coordinator writes each success immediately, so the checkpoint can be in
completion order while generation is running. After workers finish, it is
atomically restored to selected input order, including after a sample failure.
Only consume the dataset after generation finishes; after interruption, resume
the run to restore ordering before scoring.

For a fresh scoring run, set `scoring.run_id` to a new identifier and
`scoring.resume: false`, then run:

```powershell
uv run python -m pipelines.run_evaluation --config config/evaluation.yaml
```

Set `scoring.resume: true` and retain the same explicit run ID to resume.
If `run_id` is null, a timestamped ID is generated for a fresh scoring run;
use the reported ID when configuring a later resume. Failed samples are retried
as whole samples, and final aggregates include successful samples from all
attempts. Scoring concurrency settings can change between attempts.

Resume requires the same input bytes, selected sample IDs, models and
pipeline-specific execution identity. Generation additionally checks its split,
chunking, retrieval, generation limit, vector collection path/name/distance,
and hash of the effective prompt. Scoring checks the metric names. Changing
these settings requires a new run ID. Existing checkpoints without a matching
manifest cannot be resumed automatically; retain them and start a new run.
Manifests do not contain credentials or prompt text.

Records are flushed as they complete. An interrupted, incomplete final JSONL
record is saved as `<run_id>.jsonl.partial-<unique-id>` before repair;
malformed complete records and duplicate or unexpected IDs are rejected.
Manifests and summaries are replaced atomically. Use a local filesystem whose
locking and atomic-replacement semantics are supported; distributed or network
filesystem coordination is not provided. The collection identity is its
configured location and name, not a fingerprint of its contents: do not modify
or rebuild a collection between attempts. Likewise, code or dependency changes
are not fingerprinted and may change results. Checkpoints and preserved partial
records can contain dataset content and should be protected accordingly.

## Graceful shutdown

The pipeline entry points handle Ctrl+C (`SIGINT`) and, where the operating
system delivers it to Python, `SIGTERM`. The handler only requests shutdown.
Dataset generation stops admitting work, cancels queued samples, waits for
running threads, checkpoints their successes and restores input order. Python
threads cannot be forcibly stopped, so this wait has no fixed deadline.

Scoring stops admitting samples and lets active evaluations finish for
`scoring.shutdown_grace_seconds` (default `30`, non-negative finite seconds;
`0` requests immediate cancellation). Completed results are checkpointed.
After the grace period, unfinished tasks are cancelled and awaited; cooperative
cancellation and resource cleanup may take longer than the configured period.
The grace period does not change API timeouts or retries and is not included in
resume compatibility. The scoring summary records `interrupted` rather than
`completed` when shutdown is observed.

After cleanup, the CLI exits with 130 for SIGINT or 143 for SIGTERM. Resume
using the same run ID and `resume: true` as described above; only incomplete
samples are retried. Repeated signals do not force-stop running work. Python can
install signal handlers only in its main thread; callers running a pipeline in
a worker thread must coordinate shutdown explicitly. Windows console Ctrl+C is
supported, but external process termination on Windows may bypass Python's
SIGTERM handler. Force-kill, machine loss and non-cooperative blocking work cannot
be made graceful by this mechanism.
