# RAGAS Evaluation Framework

## Project overview

This repository is a reproducible evaluation framework for retrieval-augmented
generation (RAG) over an insurance policy. It separates answer generation from
evaluation, compares judges and controlled retrieval configurations, and keeps
holdout results distinct from development results. The project emphasizes
traceable datasets and indexes, resumable execution, offline verification, and
transparent reporting rather than claiming benchmark-level or statistical
superiority.

The completed evaluation covers **35 development samples** and a separate
**15-sample holdout**, five RAGAS metrics, GPT-4o/GPT-5 judge comparison, two
controlled RAG experiments, and a frozen-baseline holdout run. The local
quality-gate thresholds remain advisory, unapproved, and unenforced.

### Engineering capabilities

- Configuration-validated ingestion, generation, scoring, and orchestration.
- Versioned index and dataset provenance, plus checkpoint/resume workflows.
- Offline tests and network isolation for ordinary CI.
- Component-level logs and telemetry for API attempts, tokens, estimated cost,
  duration, retries, and completeness.
- Three-level advisory quality gates and paired experiment comparisons.
- A local React dashboard for exploring evaluation runs and their provenance.

## Architecture

```mermaid
flowchart LR
    PDF["Policy PDF<br/>(local source)"] --> ING["Ingestion<br/>chunk + embed"]
    ING --> IDX["Verified vector index<br/>manifest + fingerprint"]
    GOLD["Golden development<br/>and holdout samples"] --> GEN["RAG generation<br/>retrieve + answer"]
    IDX --> GEN
    GEN --> DATA["Generated dataset<br/>checkpoint + provenance"]
    DATA --> SCORE["RAGAS scoring<br/>five metrics"]
    GOLD --> SCORE
    GEN -. "API and execution events" .-> TEL["Telemetry<br/>usage, cost, duration"]
    SCORE -. "API and execution events" .-> TEL
    IDX -. "manifest" .-> EXPORT["Local dashboard exporter"]
    DATA -. "local artifacts" .-> EXPORT
    SCORE -. "scores and summaries" .-> EXPORT
    TEL -. "sanitized telemetry" .-> EXPORT
    EXPORT --> SNAP["Ignored local JSON snapshot"]
    SNAP --> UI["React dashboard<br/>nine analytical views"]
```

Ingestion, generation, and scoring are separate operations. The dashboard
consumes a local exported snapshot and does not call model APIs. Generated
datasets, vector stores, telemetry, reports, logs, and dashboard snapshots are
local artifacts and are excluded from Git.

## Technology stack

| Area | Technologies |
| --- | --- |
| Evaluation and orchestration | Python 3.13+, RAGAS, OpenAI Python SDK |
| Retrieval and data | ChromaDB, tiktoken, PyPDF, NumPy |
| Configuration and validation | Pydantic, PyYAML |
| Python tests | pytest |
| Dashboard | React 19, TypeScript, Vite, Recharts |
| Frontend quality checks | Vitest, Testing Library, oxlint |
| Dependency management and CI | uv, npm, GitHub Actions |

## Repository map

```text
config/                 Versioned RAG, evaluation, telemetry, and gate settings
data/golden/            Tracked development and holdout reference samples
evaluation/             RAGAS evaluation and scoring support
pipelines/              Ingestion, generation, scoring, and orchestration CLIs
quality_gates/          Advisory gate evaluation
rag/                    Retrieval, embedding, generation, and vector-store code
telemetry/              Local execution and API-usage telemetry
tests/                  Offline Python unit and integration tests
utils/                  Validation, comparison, reporting, and export utilities
dashboard/              React dashboard, tests, and package lockfile
pyproject.toml, uv.lock Python dependency manifest and lockfile
dashboard/package.json  Frontend dependency manifest
dashboard/package-lock.json Frontend dependency lockfile
.github/workflows/      GitHub Actions offline CI
```

## Quick start

### Prerequisites and installation

- Python 3.13 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- [Node.js 22](https://nodejs.org/en/download) and npm for the dashboard (the
  same Node major version used by CI).

Install the locked Python and dashboard dependencies from the repository root:

```powershell
uv sync --locked --group dev
npm --prefix dashboard ci
```

### Environment variables

Model names are supplied through the process environment. For example, in
PowerShell:

```powershell
$env:GENERATION_MODEL = "gpt-4o-mini"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:JUDGE_MODEL_GPT4O = "gpt-4o"
$env:JUDGE_MODEL_GPT5 = "gpt-5"
```

Live API stages additionally require `OPENAI_API_KEY`; set it from a secure
secret store in the process environment. The following is a placeholder, not
a usable value:

```powershell
$env:OPENAI_API_KEY = "<set securely at runtime>"
```

Do not paste a real key into this README, source files, command transcripts,
or committed environment files. The repository ignores `.env` files, but that
is not a substitute for secure secret handling. Offline tests and
configuration validation do not require an API key.

### Offline verification

```powershell
uv run python -m utils.validate_configs
uv run python -m pytest -m "not live"
npm --prefix dashboard test
npm --prefix dashboard run typecheck
npm --prefix dashboard run lint
npm --prefix dashboard run build
```

The default pytest configuration also deselects tests marked `live`. The
offline suite uses the network guard; ordinary tests and CI must not make
external model API calls.

### Local dashboard

The exporter reads local evaluation artifacts and writes an ignored snapshot.
Export and start the dashboard from the repository root:

```powershell
uv run python -m utils.dashboard_export
npm --prefix dashboard run dev
```

Open the localhost URL printed by Vite. Do not publish the generated snapshot:
it can contain evaluation questions, answers, and retrieved context.

### Opt-in live evaluation

Live evaluation is a separate, potentially billable operation. Before
execution, provide the source policy PDF at `data/documents/`, inspect the
selected configuration and its run IDs, confirm the required local index and
datasets, and explicitly authorize the expected spend. The source PDF and
generated execution artifacts are not included in the repository. The
orchestration CLI supports a preflight `--dry-run`; actual API stages require
both `--allow-api` and an operator-provided `--spending-allowance-usd`.
That allowance is a stopping threshold, not a provider-enforced spending cap.
See [orchestration and offline CI](#orchestration-and-offline-ci) for example
commands and safeguards.

## Contents

- [Project overview](#project-overview)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository map](#repository-map)
- [Quick start](#quick-start)
- [Source policy and golden datasets](#source-policy-and-golden-datasets)
- [Development evaluation and judge comparison](#development-evaluation-and-judge-comparison)
- [Controlled RAG experiments](#controlled-rag-experiments)
- [Final holdout validation](#final-holdout-validation)
- [Local evaluation dashboard](#local-evaluation-dashboard)
- [Reliability, telemetry, provenance, and resume](#reliability-telemetry-provenance-and-resume)
- [Orchestration and offline CI](#orchestration-and-offline-ci)
- [Limitations and licensing](#limitations-and-licensing)

## Source policy and golden datasets

The golden datasets in `data/golden/` were prepared for educational RAG
evaluation purposes using information from:

- **Insurer:** The New India Assurance Co. Ltd.
- **Document:** New India Mediclaim Policy.
- **UIN:** NIAHLIP23187V052223.
- **Official policy PDF:** [New India Mediclaim Policy](<https://www.newindia.co.in/assets/docs/know-more/health/new-india-mediclaim-policy/PolicyClauseNewIndiaMediclaimPolicy(NIAHLIP23187V052223).pdf>)
- **Official terms and conditions:** [The New India Assurance Co. Ltd.](https://www.newindia.co.in/terms-and-conditions)

The original policy PDF is not distributed through this repository. This
project is independent and is not affiliated with or endorsed by The New India
Assurance Co. Ltd.

## Reliability, telemetry, provenance, and resume

The following implementation notes describe the framework's operational
behavior and local artifact handling.

## API reliability

API reliability settings are in `config/api_reliability.yaml`.

- Rate limiting is shared between factories with the same configuration in one
  process. It is not coordinated across processes.
- Token reservations are estimates, not guaranteed provider token accounting.
  `default_output_tokens` is a fallback reservation, not an output limit.
- Instructor retries invalid structured outputs; the OpenAI SDK retries
  eligible HTTP failures. These separate retry budgets can combine.
- Centralized endpoint timeouts override individual request timeout settings.
  HTTP timeouts are not end-to-end execution deadlines.

## Execution telemetry and estimated cost

Dataset generation and scoring write `<run_id>.telemetry.jsonl`,
`<run_id>.telemetry.manifest.json`, `<run_id>.telemetry.summary.json`, and
`<run_id>.telemetry.lock` beside their checkpoints. Ingestion writes the same
artifacts under `logs/telemetry/` with a generated run ID. The JSONL event
schema and summary schema are versioned. Events are flushed as they occur;
the summary is atomically refreshed at execution start and completion. A
`running` summary is not a final total. Keep these files together when
resuming or retaining a run.

Each execution has a new execution ID, including on resume. Sample and metric
events record status, duration and, for completed metrics, scores. HTTP events
contain sample/metric attribution, a logical call ID, SDK request ID, individual
HTTP attempt ID, endpoint, model, status, safe failure category, duration,
limiter acquisition time, optional provider request ID, provider usage, and
the pricing configuration identity. Judge calls also have start and finish
events with status, including calls that fail or are cancelled before HTTP
dispatch. Such calls have no HTTP attempts and cannot be attributed to a model
from an HTTP request. The SDK retry index distinguishes HTTP
retries from multiple SDK requests within one Instructor logical judge call.
Retrieval, generation, judge and scoring embedding consumption can be separated
by their component and operation fields. Worker threads receive separate copies
of the execution context; asynchronous tasks inherit scoped contexts.

The summary groups totals by model, execution attempt, sample, metric and
component, with per-sample/metric executions and logical-call-to-HTTP-attempt
links. For example, a sanitized event can look like:

```json
{"event":"http_attempt","sample_id":"sample-1","metric":"faithfulness",
 "logical_call_id":"<id>","sdk_request_id":"<id>","http_attempt_id":"<id>",
 "endpoint":"/chat/completions","model":"gpt-4o","status_code":200,
 "usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,
          "cached_input_tokens":4,"reasoning_tokens":2},
 "cost":"0.00007","pricing_id":"<sha256>"}
```

`input_tokens`, `output_tokens`, and `total_tokens` are provider-reported,
not rate-limit estimates. Cached input is a subset of input and reasoning
tokens are a subset of output; neither is added again. Unknown provider usage
is `null`, and aggregate completeness flags distinguish known subtotals from
complete totals. Failed requests, cancelled requests, and earlier attempts
remain in the event stream and aggregates. If earlier checkpoint results have
no matching successful or failed sample telemetry, a resumed checkpoint has no
prior telemetry execution, an incomplete JSONL tail is recovered, or a previous
execution has no finish event, historical usage and cost are marked incomplete.
Known recorded usage and cost remain available as subtotals.

`config/model_pricing.yaml` is a validated, USD per-million-token price table
with input, cached-input and output rates for each model, including embeddings.
Version `2026-12-01` contains standard API token prices verified on that date
against [OpenAI's pricing page](https://developers.openai.com/api/docs/pricing).
Embedding pricing is a flat input-token rate: its required cached-input field
equals the input rate and its output field is zero because the embeddings
endpoint has no output tokens. These are schema representations, not separate
published cached-input or output rates. Update the version when prices change.
For configured rates, estimated cost is `(uncached input * input rate + cached
input * cached rate + output * output rate) / 1,000,000`. Missing prices,
missing usage, or unknown cached tokens when the input rates differ produce
unknown (`null`) cost, not zero. Each HTTP event retains the SHA-256 identity of
the pricing configuration used for it; changing prices does not reprice old
events. Costs are estimates for standard token pricing, not invoices; other
service tiers, discounts, tools and non-token charges are not modeled.

Events intentionally exclude prompts, retrieved contexts, responses, request
headers and exception messages. Model names, run IDs, sample IDs, metric names
and provider request IDs in the recognized `req_` plus 32 lowercase hexadecimal
format are retained as operational metadata; other request-ID formats are
omitted. Do
not put credentials or sensitive content in those identifiers. These artifacts
are not an absolute guarantee against sensitive metadata, so restrict access
and apply an appropriate retention policy. Streaming response bodies do not
currently provide usage to the interceptor and are marked incomplete. A
telemetry write/finalization failure is surfaced as an execution failure; do
not treat a stale summary as complete. Telemetry uses local filesystem locking
and is not a distributed collector.

## Index compatibility and provenance

Successful ingestion writes a versioned manifest under
`<vector_store.persist_directory>/index_manifests/<sha256-of-collection-name>.json`.
It is created atomically only after the stored collection is checked against the
ingested chunks and embeddings. A failed ingestion can leave an incomplete
collection, but it does not establish a trusted manifest; use a new collection.
Example, with hashes shortened for illustration:

```json
{
  "schema_version": 1,
  "collection_name": "documents-500",
  "collection_id": "<chroma-collection-uuid>",
  "source_documents": [{"name": "document.pdf", "sha256": "<sha256>"}],
  "embedding_model": "text-embedding-3-small",
  "embedding_dimensions": 1536,
  "chunking": {"chunk_size": 500, "chunk_overlap": 50, "encoding": "cl100k_base"},
  "distance_metric": "cosine",
  "indexed_chunk_count": 120,
  "indexed_content_sha256": "<sha256>",
  "index_fingerprint": "<sha256>",
  "created_at": "2026-12-01T00:00:00Z",
  "ingestion_run_id": "<run-id>"
}
```

The content digest covers sorted chunk IDs, indexed text, all metadata and
the actual stored float32 embeddings. The index fingerprint additionally binds
the collection UUID, document hashes, model, dimensions, chunking, distance
metric and count. Ingestion compares stored embeddings to the submitted
vectors with floating-point tolerance because Chroma's cosine storage can
round them; subsequent compatibility checks fingerprint the stored values
exactly. Document names and hashes are retained as operational metadata.

Before dataset generation, the framework validates the manifest, current PDF
bytes, model name, chunking, actual collection identity, distance metric,
dimensions, count and stored contents. No embedding request is made for this
check. Index validation is point-in-time: do not modify the collection or
source documents during generation. The configuration has no independently
declared model dimension; a provider silently changing dimensions for the same
model cannot be detected without a new embedding request.

The generation checkpoint binds the index fingerprint. A completed dataset
also has `<run_id>.provenance.json`, bound to the dataset's SHA-256, with the
index manifest and retrieved chunk-to-document/page attribution. Scoring
copies this provenance into its run metadata and summary without opening the
current index. Datasets without a sidecar can still be scored, but their index
provenance is unknown. A malformed or mismatched sidecar is rejected. Run IDs
in checkpoint and telemetry artifacts allow dashboard consumers to associate
ingestion, generation and scoring runs.

Changing Top K or the judge does not invalidate an index. A Top K change does
change the generation checkpoint identity and requires a new generation run;
changing the judge requires a new scoring run. Use separate collections for
different chunk sizes, overlaps, tokenizers or embedding models.

### Legacy indexes and explicit rebuild

An existing collection without a verified manifest is not automatically
trusted or backfilled. Existing generation checkpoints without an index
fingerprint cannot be resumed safely. Preserve the old collection and create a
new one; ingestion uses the configured embedding service and incurs API usage:

```powershell
Copy-Item .\config\rag.yaml .\config\rag-new-index.yaml
# Edit the copy: choose a new vector_store.collection_name and desired chunking.
uv run python -m pipelines.ingest_documents --config .\config\rag-new-index.yaml
```

Point `rag_config_path` in the evaluation configuration at the new file, set a
new `generation.run_id` with `resume: false`, and run dataset generation.
For 500- and 1000-token experiments, repeat with distinct config copies and
collection names. No automatic deletion or rebuilding of old collections is
performed.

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
filesystem coordination is not provided. Do not modify or rebuild a collection
between attempts. Code or dependency changes are not fingerprinted and may
change results. Checkpoints and preserved partial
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

## Local evaluation dashboard

The optional React dashboard reads a versioned snapshot exported from local
datasets, index manifests, run summaries and telemetry. It does not call model
APIs or modify evaluation artifacts. The exporter writes
`dashboard/public/data/dashboard.v1.json`; this generated file is ignored by
Git and should remain local because it includes dataset questions, answers and
retrieved context.

From the repository root, export the current local artifacts and launch the
dashboard:

```powershell
uv run python -m utils.dashboard_export
Set-Location .\dashboard
npm ci
npm run dev
```

Open the localhost URL printed by Vite. After adding or changing local
artifacts, rerun the exporter and use **Refresh dashboard data**. The app
provides nine views:

1. **Overview** — run status, aggregate scores, sample distributions, and
   telemetry completeness.
2. **Sample explorer** — filter samples and inspect references, answers,
   retrieved contexts, metric scores, and attributed API activity.
3. **Metric analytics** — per-sample score distributions and metric-level
   execution consumption.
4. **Tokens & cost** — provider-reported usage and estimated costs by model,
   pipeline stage, sample, metric, and HTTP attempt.
5. **API trace explorer** — logical SDK calls and individual HTTP attempts,
   including retry distinctions.
6. **Experiment comparison** — compare runs and paired reports while exposing
   dataset, index, configuration, and telemetry differences.
7. **Index & provenance** — inspect index manifests and dataset-to-run
   lineage.
8. **Execution history** — review pipeline runs, attempts, failures, resumed
   work, and artifact-health diagnostics.
9. **Quality gates** — review versioned individual-sample, aggregate, and
   business-critical assessments; proposed thresholds are not enforced.

Unknown, incomplete, or incompatible data is shown as unavailable rather than
inferred as zero. Comparisons suppress score deltas when dataset hashes or
sample coverage differ.

For offline checks and a production bundle:

```powershell
Set-Location .\dashboard
npm run typecheck
npm run test
npm run lint
npm run build
```

The exporter limits structured telemetry to recognized fields and safe
identifiers, and excludes raw exceptions and request payloads. Dataset text is
intentionally displayed by this local tool and is not scrubbed; the snapshot
must be treated as sensitive local data. The dashboard does not upload data,
but this is not an absolute guarantee against sensitive content in source
artifacts.

## Development evaluation and judge comparison

### Metrics and evaluation methodology

The framework evaluates a fixed generated dataset against its golden
references using five existing RAGAS metrics:

| Metric | What it assesses |
| --- | --- |
| `context_precision` | Whether retrieved context is relevant to the question. |
| `context_recall` | Whether retrieved context covers evidence in the reference. |
| `faithfulness` | Whether generated answer claims are supported by retrieved context. |
| `answer_relevancy` | Whether the answer addresses the question. |
| `answer_correctness` | Whether the answer aligns with the reference answer. |

Generation and scoring are separate runs. GPT-4o and GPT-5 judge comparisons
use the same 35 generated answers and contexts; they measure evaluator
disagreement, not a change in retrieval or generation. R8 and R9 instead
compare separately generated outputs on the same development questions. The
15-sample holdout is reserved for final descriptive validation and is not used
to tune the baseline or thresholds.

The completed baseline workflow uses the complete 35-sample development split,
`chunk_size: 500`, `chunk_overlap: 100`, and `top_k: 3`. It writes to a
dedicated vector-store directory and collection. Generation and both judge
runs use separate configurations and distinct scoring run IDs. GPT-4o and
GPT-5 score the same immutable generated dataset with all five existing
metrics. The holdout split is excluded from development scoring and reserved
for separate final validation.

Set the model names in the current PowerShell session, then execute the stages
in order only after authorizing billable work:

```powershell
$env:GENERATION_MODEL = "gpt-4o-mini"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:JUDGE_MODEL_GPT4O = "gpt-4o"
$env:JUDGE_MODEL_GPT5 = "gpt-5"

uv run python -m pipelines.ingest_documents --config config/rag-r5-development.yaml
uv run python -m pipelines.generate_evaluation_dataset --config config/evaluation-r5-development-generation.yaml
uv run python -m utils.validate_development_run --config config/evaluation-r5-development-generation.yaml
uv run python -m pipelines.run_evaluation --config config/evaluation-r5-development-gpt4o.yaml
uv run python -m pipelines.run_evaluation --config config/evaluation-r5-development-gpt5.yaml
uv run python -m utils.judge_comparison --config config/judge-comparison-r5-development.yaml
uv run python -m utils.quality_gates --config config/quality-gates-r5-development.yaml --run-id r5_dev_gpt4o_20261201
uv run python -m utils.quality_gates --config config/quality-gates-r5-development.yaml --run-id r5_dev_gpt5_20261201
uv run python -m utils.dashboard_export
```

Ingestion must finish before generation. Generation must finish with its
provenance sidecar before either scoring run starts. Both judge runs validate
the dataset hash, sample IDs, metric set, generation run, and index fingerprint
before comparison. The offline validation command between generation and
scoring checks the complete development count, unique ordered IDs, unchanged
golden-sample fields, generation manifest, source/index compatibility, and
retrieved-chunk provenance against the local vector store; it makes no API
calls. The comparison artifact includes aggregate and paired
per-sample deltas, per-metric call/usage/cost/duration totals, retry and
completeness data. A judge score difference describes evaluator disagreement
on the same answers and contexts; it does not by itself establish a change in
RAG quality or identify a superior judge.
Per-metric duration is the sum of recorded metric execution durations and can
exceed run wall-clock duration when samples execute concurrently.

### GPT-4o and GPT-5 judge comparison

Both completed judge runs scored the same 35 development samples. The table
shows their aggregate scores and the descriptive GPT-5-minus-GPT-4o difference:

| Metric | GPT-4o | GPT-5 | GPT-5 − GPT-4o |
| --- | ---: | ---: | ---: |
| Context precision | 0.759524 | 0.780952 | +0.021429 |
| Context recall | 0.871429 | 0.857143 | -0.014286 |
| Faithfulness | 0.864524 | 0.724150 | -0.140374 |
| Answer relevancy | 0.773451 | 0.755598 | -0.017853 |
| Answer correctness | 0.614185 | 0.648420 | +0.034235 |

This disagreement is not evidence that the RAG system changed or that either
judge is more accurate. It warrants review of the affected judgments against
the question, reference, answer, and retrieved evidence. Only one run per judge
is available, so judge variability is not estimated.

The comparison command writes the configured JSON report under
`reports/metrics/judge_comparisons/`. Each gate command writes a distinct
`quality_gates/results/<scoring-run-id>_<proposal-id>.json` artifact. These
generated results are ignored by Git and discovered by the local dashboard
exporter. The proposed gate results are informational until thresholds are
explicitly approved and enforcement is enabled.

GPT-4o and GPT-5 use the same metric and scoring methodology. The GPT-5
scoring configuration sets `judge_max_completion_tokens: 4096`; GPT-4o's
model parameters remain unchanged. This judge completion budget is separate
from the RAG generation `max_output_tokens` setting.
`default_output_tokens` is a rate-limit reservation estimate, not a response
limit; GPT-5 reasoning/output usage may increase actual cost and may exceed
that estimate. Review actual telemetry and completeness before interpreting
the comparison.

The quality-gate configuration is versioned and currently marked `proposed`,
with enforcement disabled. Its sample / aggregate / critical recommended
minimums are:

| Metric | Sample recommendation | Aggregate recommendation | Critical recommendation |
| --- | ---: | ---: | ---: |
| Context precision | 0.60 | 0.80 | 0.85 |
| Context recall | 0.60 | 0.80 | 0.90 |
| Faithfulness | 0.70 | 0.85 | 0.90 |
| Answer relevancy | 0.60 | 0.80 | 0.85 |
| Answer correctness | 0.70 | 0.80 | 0.90 |

These are provisional discussion values, not approved policy. They are
intended to flag weak evidence selection, missed policy evidence, unsupported
claims, irrelevant answers, and factual disagreement; critical samples use
stricter floors. Critical business checks map factual correctness to answer
correctness, policy-condition coverage to context recall, and unsupported
answer grounding to faithfulness. Thresholds require explicit approval metadata
before enforcement can be enabled. Gate results distinguish pass, fail, and
incomplete; failed, missing, or invalid results are never substituted with
zero. The offline gate evaluator makes no LLM calls.

The configuration IDs in these commands are one-shot fresh-run identities.
Do not rerun billable stages with the same IDs after artifacts exist. To make a
new execution, choose new generation/scoring IDs and update the comparison and
gate invocations to reference those exact artifacts; do not overwrite or mix
datasets, provenance, or judge runs.

The completed 35-sample development evaluations recorded **$1.60108304 for
GPT-4o** and **$4.42898731 for GPT-5**, or **$6.03007035 combined**. These are
known recorded estimates, not guaranteed provider-billed totals:
GPT-5's historical telemetry reports `history_complete`,
`usage_complete`, and `cost_complete` as false, so its recorded usage and cost
may be incomplete. Preserve and display these completeness indicators in
reports; do not present the combined amount as a complete final bill.
The earlier pre-execution planning estimate of about **$2.51** was based on
smoke-run usage and is not the completed-run expenditure. Check current
pricing and set an acceptable budget before any new execution.

For subsequent development RAG experiments, GPT-4o is the provisional primary
judge and GPT-5 is a secondary judge for selected critical cases and
significant disagreements. This is an operational choice, not a conclusion
that GPT-4o is more accurate. Quality thresholds remain proposed, unapproved,
and unenforced. Retrieval gaps documented for follow-up include INS_022
(menopause sublimit), INS_032 (domiciliary exclusion), and INS_034 (cashless
denial rule).

To refresh the local dashboard after producing artifacts, run the exporter
command above, then start the dashboard as described in the preceding section.
Comparison and quality-gate outputs are included in the exported snapshot with
an allowlisted projection; raw answers, contexts, and unknown fields from those
reports are not copied into these new report sections.

## Controlled RAG experiments

The prepared experiments compare against the existing development baseline
without changing it:

| Run | Chunk size / overlap | Retrieval Top K | Index action |
| --- | --- | ---: | --- |
| Baseline | 500 / 100 | 3 | Reuse the already verified baseline index |
| Experiment A — chunking | 1000 / 100 | 3 | Build a new isolated index and manifest |
| Experiment B — retrieval | 500 / 100 | 5 | Reuse the verified baseline index; do not ingest |

All use the same 35 development questions and golden references,
`gpt-4o-mini` generation, `text-embedding-3-small` embeddings, GPT-4o as the
primary judge, and the same five existing metrics. Experiment configs have
separate generation/scoring run IDs, checkpoints and telemetry. They retain
resume support. Generation is not guaranteed to be deterministic; provider
behavior, execution timing and other uncontrolled variation can affect output.
The comparator checks ordered sample identity, golden fields, dataset hashes,
retrieved-context and answer fingerprints, provenance, index identity, metric
pairing and telemetry completeness. It does not infer a quality win from scores
alone. Raw answers and retrieved text are not copied into the comparison report
or dashboard comparison projection.

Before any billable execution, inspect the execution configs and run the
offline identity check:

```powershell
uv run python -c "from utils.config_loader import load_config; from config.experiment_comparison_schemas import ExperimentComparisonConfig; from utils.experiment_comparison import validate_experiment_configuration; [print(validate_experiment_configuration(load_config(path, ExperimentComparisonConfig))) for path in ('config/experiment-comparison-r8-chunk-1000.yaml', 'config/experiment-comparison-r9-top-k-5.yaml')]"
```

The prepared comparison and advisory quality-gate configs are:
`config/experiment-comparison-r8-chunk-1000.yaml`,
`config/experiment-comparison-r9-top-k-5.yaml`,
`config/quality-gates-r8-chunk-1000.yaml`, and
`config/quality-gates-r9-top-k-5.yaml`. Gate thresholds are unchanged from the
baseline proposal, remain unapproved, and are not enforced.

### Completed experiment results (2026-12-02)

Both experiments ran after explicit approval against all 35 ordered
development samples. R8 and R9 each have 35 completed scores for all five
metrics. The existing baseline dataset, results and index were preserved.

| Metric | Baseline | R8 mean (delta) | R8 improved / regressed | R9 mean (delta) | R9 improved / regressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context precision | 0.7595 | 0.7905 (+0.0310) | 9 / 9 | 0.7621 (+0.0025) | 4 / 2 |
| Context recall | 0.8714 | 0.8571 (-0.0143) | 3 / 3 | 0.8857 (+0.0143) | 1 / 0 |
| Faithfulness | 0.8645 | 0.8007 (-0.0638) | 4 / 9 | 0.8595 (-0.0050) | 4 / 5 |
| Answer relevancy | 0.7735 | 0.7905 (+0.0171) | 13 / 16 | 0.7804 (+0.0070) | 15 / 13 |
| Answer correctness | 0.6142 | 0.6230 (+0.0088) | 18 / 15 | 0.5899 (-0.0243) | 17 / 15 |

R8 improved aggregate precision but reduced faithfulness. R9 improved
aggregate recall but reduced answer correctness. Sample-level directions are
mixed; these exploratory runs do not establish statistical superiority.
**The provisional selected configuration remains the baseline: 500-token
chunks, 100-token overlap, Top K 3.**

Critical-scenario review:

- **INS_022:** Both experiments retrieved the menopause clause and generated
  the 24-month waiting period and 25% sublimit; the baseline retrieval missed
  that evidence.
- **INS_032:** Both experiments still answered that domiciliary care is
  covered when no hospital room is available. Neither retrieved the decisive
  exclusion, so the answer remains incorrect.
- **INS_034:** R9 retrieved the clause allowing reimbursement papers after a
  cashless facility denial, but the answer still abstained as insufficient
  information. This scenario remains unresolved.

The advisory gates failed overall. R8 had 8/35 individual samples pass,
1/5 aggregate metrics pass, and 1/19 critical samples pass. R9 had 6/35,
2/5, and 1/19 pass respectively. Thresholds remain unchanged, provisional,
unapproved and unenforced.

The per-run quality-gate JSON files are generated local artifacts and are not
included in Git. They were not present in `quality_gates/results/` during this
documentation pass, so the counts above are retained from the existing
execution record and could not be independently recomputed from per-sample
gate output here.

Recorded known incremental costs were **$3.85749349**: $0.00046852 for the
R8 index ingestion, $0.01113719 for R8 generation, $0.01096964 for R9
generation, $1.81461930 for R8 scoring, and $2.02029884 for R9 scoring.
R9 reused the baseline index. These are known telemetry estimates, not a
guaranteed provider-billed total. Scoring history is complete, but
`usage_complete` and `cost_complete` are false for both experiment runs:
three retried network-error attempts have no recorded usage or cost. Missing
amounts remain unknown and are not imputed.

The paired reports are
`reports/metrics/experiment_comparisons/r8_chunk1000_vs_r5_baseline.json` and
`reports/metrics/experiment_comparisons/r9_topk5_vs_r5_baseline.json`.
Quality-gate reports are stored under `quality_gates/results/`. The dashboard
export includes both comparisons and keeps telemetry completeness visible.
Do not rerun billable stages or overwrite these artifacts without separate
authorization.

Experiment B's generation validator confirms reuse of the baseline manifest
and actual collection; it does not rebuild the index. The comparison reports
paired metric changes, per-sample improvements/regressions, critical-scenario
indicators, answer/context fingerprints, token/cost/call/retry/duration
telemetry and provenance. Run telemetry may be incomplete; unknown usage and
cost remain unknown. Repeatability and judge variability cannot be estimated
from one run per configuration. The dashboard comparison page presents these
as evidence for review, not an automatic declaration that either experiment
is better.

## Final holdout validation

The final holdout evaluation has completed using the frozen provisional
baseline: 500-token chunks, 100-token overlap, Top K 3, `gpt-4o-mini`
generation, `text-embedding-3-small` embeddings, GPT-4o judging, and the same
five RAGAS metrics. It reused the existing `insurance_policies_r5_dev_500`
index without rebuilding it: 71 chunks, fingerprint
`b06ad665b4c103c710a68ad162fd970abf7199bdf733a6a61f1df0038032cf91`.

Generation run `r11_holdout_gen_20261202` produced 15/15 unique holdout
samples, with nonempty responses and three retrieved contexts per sample.
Scoring run `r11_holdout_gpt4o_20261202` completed 15/15 records with all five
metrics and no failed samples. The generated dataset SHA-256 is
`336e69486c42e0e989f19ce032b0b0bc5fa4fe1d71fbcc7e6885972d141605fe`; the
source holdout golden-set SHA-256 is
`b1047f6b94a92a6403bee75fb7b913af52969eaba5cb2d2cd1580762e541e5ef`.
The runs, manifests and dashboard export preserve the holdout split and index
provenance separately from development artifacts.

### Holdout results

The aggregate holdout scores and descriptive differences from the GPT-4o
baseline development run are:

| Metric | Development (35) | Holdout (15) | Holdout minus development |
| --- | ---: | ---: | ---: |
| Context precision | 0.759524 | 0.611111 | -0.148413 |
| Context recall | 0.871429 | 0.800000 | -0.071429 |
| Faithfulness | 0.864524 | 0.778788 | -0.085736 |
| Answer relevancy | 0.773451 | 0.695666 | -0.077785 |
| Answer correctness | 0.614185 | 0.450067 | -0.164118 |

These are different sample sets, not paired results. The deltas are descriptive
only; the single 15-sample holdout run does not establish statistical
significance or generalization certainty.

The holdout **failed the provisional advisory quality gates**: 1/15 samples
passed individual thresholds and 14/15 failed; 1/5 aggregate metric thresholds
passed (context recall), and 0/7 business-critical samples passed. The
business-check pass counts were 0/7 for factual correctness, 6/7 for policy
conditions, and 3/7 for unsupported-answer grounding. The thresholds remain
proposed and unapproved, and enforcement remains disabled. No thresholds or
frozen evaluation settings were tuned in response to these results.

The holdout's per-sample quality-gate JSON was not available under
`quality_gates/results/` during this documentation pass. These counts are
retained from the existing execution record and were not independently
recomputed from individual gate results.

### Concerning RAG cases

- **INS_041 — factual answer/calculation error:** Retrieved evidence states
  oral chemotherapy is limited to 10% of the sum insured, subject to a maximum
  of ₹1 lakh. For ₹8 lakh, the answer should be ₹80,000, but the generated
  answer gave the ₹1 lakh maximum.
- **INS_042 — retrieval omission and abstention:** Retrieved contexts did not
  contain the rule that the specific waiting period applies afresh to the
  increased portion after an enhancement. The answer abstained, while the
  reference says the rule applies to the extent of the increase.
- **INS_045 — retrieval omission and abstention:** Retrieved contexts did not
  contain the exclusion for treatment outside India. The answer said coverage
  could not be determined, while the reference says such treatment is
  excluded.
- **INS_049 — missed decisive deadline and incorrect answer:** Retrieval
  included the general 30-day claim decision clause but missed the
  investigation-specific rule: investigation is to be completed within 30
  days, and the insurer has 45 days to settle or reject after receiving the
  last necessary document. The answer incorrectly gave 30 days for the
  settlement/rejection deadline.

### Judge-sensitive and ambiguous cases

For **INS_039, INS_043, INS_044, and INS_047**, the generated answers align
with their references and relevant evidence is present in retrieved contexts,
yet GPT-4o answer-correctness scores are below the proposed threshold. These
are judge/metric-sensitive findings for manual review, not confirmed RAG answer
errors. **INS_050** is separately ambiguous: the question does not identify a
procedure or circumstances, and the answer asks for details in line with the
reference's uncertainty; low metric scores should not be treated as a clear
factual failure.

### Cost, telemetry, and limitations

The telemetry-estimated cost was **$0.00292686 for generation** and
**$0.69073336 for scoring**, totaling **$0.69366022**. Generation recorded
17,786 tokens, 15 LLM calls and 15 embedding calls; scoring recorded 236,235
tokens, 180 LLM calls, 60 embedding calls, and 240 HTTP attempts. Both runs
recorded zero retries. Usage, known cost, and execution history are marked
complete. This is a telemetry estimate, not the provider's final billed
amount.

The findings warrant review of the missed policy clauses and the INS_041
calculation error. The holdout results must not be used to tune the baseline or
quality thresholds. No additional evaluation or API calls were performed
after this frozen run.

## Orchestration and offline CI

The orchestration CLI coordinates the existing ingestion, generation, scoring,
quality-gate, and dashboard-export commands; ingestion is opt-in. The default
`all` stage selection runs generation, scoring, quality gates, and dashboard
export after configuration/environment and index preflight. Existing checkpoint
manifests and locks remain authoritative for resume compatibility and concurrent
run prevention. A failed stage stops subsequent work and returns a nonzero exit
code. Advisory RAGAS failures are reported but do not fail the workflow unless
the existing gate configuration is explicitly approved and enforcement is
enabled.

Validate repository schemas without requiring a source PDF or local execution
artifacts:

```powershell
uv run python -m utils.validate_configs
```

Run a local preflight with the frozen holdout configuration. This checks local
configuration, model-name environment variables, the holdout dataset, and the
verified index; it does not start a pipeline or make API calls:

```powershell
$env:GENERATION_MODEL = "gpt-4o-mini"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:JUDGE_MODEL_GPT4O = "gpt-4o"
uv run python -m pipelines.orchestrate_evaluation --config config/evaluation-r11-holdout-generation.yaml --dry-run
```

The dry run needs these model-name settings but does not require
`OPENAI_API_KEY`.

For an explicitly authorized local execution, select stages and provide both
`--allow-api` and an operational allowance:

```powershell
uv run python -m pipelines.orchestrate_evaluation --config config/evaluation-r11-holdout-generation.yaml --stages generation,scoring,quality-gates,dashboard-export --allow-api --spending-allowance-usd 1.50
```

The allowance is an operator acknowledgement/stopping threshold, not a
provider-side hard cap. Existing telemetry estimates usage and cost; the
orchestrator does not guarantee that provider expenditure stays below the
allowance. `ingestion` is excluded from `all`; add it explicitly only when a
new, empty collection and the required source PDFs are available. An existing
or incompatible collection is never silently rebuilt.

The [**RAGAS Framework — Build & Test**](.github/workflows/offline-ci.yml)
workflow runs on pull requests targeting `main` and pushes to `main`. It
validates committed configuration schemas, runs Python tests with `live` tests
deselected, runs frontend tests, TypeScript checking, lint, and a production
build, and checks Git whitespace. It requires no OpenAI credentials, source
policy PDF, generated datasets, telemetry, reports, or local vector stores.
Ordinary CI cannot initiate a live evaluation. Its seven-day Actions artifact
contains only test XML and the static dashboard build; those outputs do not
contain evaluation datasets or run telemetry.

A manual live GitHub Actions workflow is intentionally deferred. GitHub-hosted
runners do not have the ignored source PDF, vector stores, datasets, or
checkpoints, and this public repository has no approved secure provisioning or
encrypted artifact-recovery design. Do not upload sensitive execution
artifacts to Actions until that design is explicitly approved. The manual live
workflow and remote checkpoint recovery are both deferred. The offline
workflow never initiates live evaluation.

## Limitations and licensing

- The evaluation uses 35 development samples and one 15-sample holdout run.
  Holdout-to-development differences are descriptive, not paired estimates;
  neither the holdout nor a single experiment run establishes statistical
  superiority or broad generalization.
- Judge-sensitive findings must be reviewed separately from demonstrated
  retrieval or factual-answer errors. Judge disagreement alone is not a RAG
  regression.
- Quality-gate thresholds remain proposed, unapproved, and unenforced. The
  holdout run failed the provisional individual, aggregate, and
  business-critical assessments; no thresholds were tuned in response.
- Costs are telemetry-based estimates, not provider invoices. Historical GPT-5
  and experiment telemetry has known completeness limitations; unknown usage
  is not imputed.
- Generated datasets, vector stores, telemetry, reports, logs, quality-gate
  outputs, and dashboard snapshots are excluded from Git. A public checkout
  therefore cannot independently reproduce every locally reported result
  without the local source document and execution artifacts.
- The dashboard is intended for local use. Its snapshot can contain questions,
  answers, and retrieved contexts; do not publish it without reviewing and
  sanitizing its contents.
- No license file is included. Public visibility does not grant permission to
  reuse or redistribute this project or its golden datasets. The source policy
  is acknowledged above, and this project is not affiliated with or endorsed
  by its insurer.
