# GroundCortex - Documentation

This document covers installation, ingestion sources, the consolidation pipeline, configuration reference, and architecture.
For a project overview and quick start, see [README.md](README.md).

---

## Table of Contents

- [GroundCortex - Documentation](#groundcortex---documentation)
  - [Table of Contents](#table-of-contents)
  - [Installation \& Configuration](#installation--configuration)
    - [Option 1 - Docker](#option-1---docker)
    - [Option 2 - uv / pip](#option-2---uv--pip)
    - [GPU Setup](#gpu-setup)
    - [macOS (Apple Silicon) - 4-bit QLoRA](#macos-apple-silicon--4-bit-qlora)
    - [Network Access](#network-access)
    - [Agent System Prompt](#agent-system-prompt)
  - [Ingestion Sources](#ingestion-sources)
    - [Local File Paths](#local-file-paths)
    - [Remote URLs](#remote-urls)
    - [GroundMemory as a Source](#groundmemory-as-a-source)
    - [Source File Format](#source-file-format)
  - [The Consolidation Pipeline](#the-consolidation-pipeline)
    - [Change Detection](#change-detection)
    - [Experience Lifecycle](#experience-lifecycle)
    - [Training Scope](#training-scope)
    - [Regularization](#regularization)
    - [Example Generation](#example-generation)
    - [Training Hyperparameters](#training-hyperparameters)
    - [Adapter Stacking](#adapter-stacking)
  - [Consolidation Controller](#consolidation-controller)
    - [Enabling the Controller](#enabling-the-controller)
    - [What a Controlled Run Does](#what-a-controlled-run-does)
    - [Usage Feed Contract](#usage-feed-contract)
    - [Chunk Identity and Fingerprint](#chunk-identity-and-fingerprint)
    - [Replica Chunker](#replica-chunker)
    - [Usage Attribution](#usage-attribution)
    - [Surprise Probe](#surprise-probe)
    - [Routing](#routing)
    - [Maturation and Volatility](#maturation-and-volatility)
    - [Prioritization and Spaced Repetition](#prioritization-and-spaced-repetition)
    - [Training Scope and De-consolidation](#training-scope-and-de-consolidation)
    - [Control Metadata](#control-metadata)
    - [Abstraction Hook](#abstraction-hook)
    - [Limitations](#limitations)
  - [Cron Scheduler](#cron-scheduler)
  - [MCP Server](#mcp-server)
    - [Client Configuration](#client-configuration)
    - [Tools Reference](#tools-reference)
    - [Controlling Tool Exposure](#controlling-tool-exposure)
  - [Inference Server](#inference-server)
    - [Endpoints](#endpoints)
    - [Switching Adapters](#switching-adapters)
    - [Authentication](#authentication)
    - [OpenAI SDK Usage](#openai-sdk-usage)
  - [Programmatic Usage](#programmatic-usage)
  - [Architecture](#architecture)
    - [Architectural Layers](#architectural-layers)
      - [`config/` - Settings](#config---settings)
      - [`ingestion/` - Source Adapters](#ingestion---source-adapters)
      - [`buffer/db.py` - Database](#bufferdbpy---database)
      - [`pipeline/models.py` - Data Models](#pipelinemodelspy---data-models)
      - [`pipeline/generator.py` - Example Generator](#pipelinegeneratorpy---example-generator)
      - [`pipeline/curriculum.py` - Curriculum Manager](#pipelinecurriculumpy---curriculum-manager)
      - [`training/trainer.py` - LoRA Trainer](#trainingtrainerpy---lora-trainer)
      - [`consolidator.py` - Pipeline Orchestrator](#consolidatorpy---pipeline-orchestrator)
      - [`inference/manager.py` - Inference Manager](#inferencemanagerpy---inference-manager)
      - [`inference_server.py` - FastAPI Inference Server](#inference_serverpy---fastapi-inference-server)
      - [`mcp_server.py` - FastMCP MCP Server](#mcp_serverpy---fastmcp-mcp-server)
      - [`scheduler.py` - APScheduler](#schedulerpy---apscheduler)
      - [`__main__.py` - Entry Point](#__main__py---entry-point)
    - [PYTHONUTF8](#pythonutf8)
    - [Data Flow](#data-flow)
  - [Tech Stack](#tech-stack)
  - [Configuration Reference](#configuration-reference)
  - [CLI Commands](#cli-commands)

---

## Installation & Configuration

### Option 1 - Docker

Docker is the recommended way to run GroundCortex. It requires no Python environment setup, handles model weight caching automatically, and persists all data in host-mapped directories.

```bash
git clone https://github.com/huss-mo/GroundCortex && cd GroundCortex
cp groundcortex/config/.env.example .env
# Edit .env to configure source paths, API keys, etc.
docker compose up -d
```

All runtime data is stored under `./data/` on the host:

| Path | Contents |
|---|---|
| `./data/models/` | Hugging Face model weights (~3 GB for the default model). Downloaded once, reused across container restarts and rebuilds. |
| `./data/adapters/` | Trained LoRA adapters, one subdirectory per consolidation run. |
| `./data/groundcortex.db` | SQLite database - experiences, training runs, file hashes. |

These directories are git-ignored and docker-ignored. They are bind-mounted into the container at runtime, so `docker compose down` and rebuilds do not lose them.

### Option 2 - uv / pip

For a pip/uv install:

```bash
pip install groundcortex    # or: uv add groundcortex
groundcortex                # first run seeds ~/.groundcortex/.env.example
```

On first startup GroundCortex writes a template config to `~/.groundcortex/.env.example`. Copy and edit it to configure source paths, API keys, and other settings:

```bash
cp ~/.groundcortex/.env.example ~/.groundcortex/.env
# edit ~/.groundcortex/.env
groundcortex
```

All data (adapters, database, logs, pid file) lives under `~/.groundcortex/` by default. Override the root directory with `GROUNDCORTEX_ROOT_DIR`.

For development or Docker (from-source):

```bash
git clone https://github.com/huss-mo/GroundCortex && cd GroundCortex
uv sync                                     # or: pip install -e ".[test]"
cp groundcortex/config/.env.example .env   # keep data in ./data/ (Docker / dev)
groundcortex
```

When a `.env` file exists in the working directory it takes priority over `~/.groundcortex/.env`, so Docker and dev-from-source workflows work without touching the home directory. See [Configuration Reference](#configuration-reference).

### GPU Setup

GroundCortex automatically detects the best available compute at startup: CUDA > MPS (Apple Silicon) > CPU. No code changes or config flags are needed.

**Training performance by device:**

| Device | Notes |
|---|---|
| CUDA (NVIDIA GPU) | Uses fp16 + standard AdamW (`adamw_torch`). Fastest option. |
| MPS (Apple Silicon) | Uses fp16 + standard AdamW (`adamw_torch`). |
| CPU | Uses standard AdamW (`adamw_torch`). Practical for occasional runs; not suitable for frequent cron triggers. |

**Docker + CUDA**

The default Docker image uses CPU-only PyTorch. To build with CUDA support:

```bash
# Build with CUDA 12.4 wheels
docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
docker compose up -d
```

Then add the GPU reservation to `docker-compose.yml` under the `groundcortex` service (the block is present but commented out):

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

This requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) on the host.

**MPS (Apple Silicon)** works out of the box with CPU wheels - PyPI's default torch package includes MPS support. No special build argument is needed.

### macOS (Apple Silicon) - 4-bit QLoRA

Standard training on Apple Silicon uses fp16. To enable real 4-bit quantized LoRA training, install the `mlx` optional extra:

```bash
uv pip install -e ".[mlx]"
```

Then set `use_qlora = true` in `.env`:

```env
GROUNDCORTEX_USE_QLORA=true
```

When both conditions are met (macOS + `use_qlora=true`), GroundCortex automatically routes training and inference through [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) instead of TRL/PEFT. This is necessary because torchao's `AffineQuantizedTensor` (PlainLayout) has no MPS dispatch for the linear kernel - on MPS it silently produces garbage logits, making 4-bit training via torchao unusable on Mac. mlx-lm provides correct 4-bit training via Apple's MLX framework.

**Backend routing summary:**

| Platform | `use_qlora` | Backend | Precision |
|---|---|---|---|
| CUDA (NVIDIA) | `true` | torchao + TRL/PEFT | int4 |
| CUDA (NVIDIA) | `false` | TRL/PEFT | fp16 |
| macOS (Apple Silicon) | `true` | **mlx-lm** (requires `.[mlx]`) | **int4** |
| macOS (Apple Silicon) | `false` | TRL/PEFT | fp16 |
| CPU | `true` | TRL/PEFT (fp16 fallback) | fp16 |
| CPU | `false` | TRL/PEFT | fp32 |

**Adapter format note:** Adapters trained on Mac with `use_qlora=true` are in MLX format and cannot be loaded by a non-Mac instance (which uses PEFT format), and vice versa. This routing is intended as a temporary workaround - see `groundcortex/MLX_NOTE.md` for details and removal instructions.

Without the `.[mlx]` extra, `use_qlora=true` on macOS falls back to fp16 (no quantization).

**Large models and memory:** `mlx_lm.load()` loads the model in bf16 before quantizing, so the peak memory during load is the full bf16 size (e.g. ~70 GB for a 35B model). On Macs where this exceeds available unified memory, use a pre-quantized model from the `mlx-community` organization instead - these load directly at int4 size (~18 GB for 35B):

```env
GROUNDCORTEX_MODEL_NAME=mlx-community/Qwen3.6-35B-A3B-4bit
```

This applies only when `use_qlora=true` on macOS. The pre-quantized model is already in int4 format so GroundCortex skips the `quantize_model()` step automatically.

### Network Access

Both servers bind to `127.0.0.1` by default (localhost only). This is safe for single-machine use and requires no configuration.

**LAN access**

To accept connections from other devices on your network, set the host to `0.0.0.0` for whichever server you want to expose:

```bash
# Expose both servers
GROUNDCORTEX_MCP_HOST=0.0.0.0
GROUNDCORTEX_INFERENCE_HOST=0.0.0.0
```

Set API keys when exposing services beyond localhost - see [Authentication](#authentication).

**Public internet access**

Do not expose either server directly on the public internet. Place a reverse proxy (nginx, Caddy, Traefik) with TLS in front, and set API keys for authentication.

### Agent System Prompt

Tool descriptions alone are not enough for an agent to understand what GroundCortex is or why it would use it. Add the following block to your agent's system prompt to establish the mental model. The block is self-contained and composable - paste it alongside any existing system prompt instructions without modification.

```
## GroundCortex - Persistent Memory Consolidation

GroundCortex is a local service that permanently encodes knowledge into an LLM's
weights by training a LoRA adapter on a set of configured source files. Unlike
context injection or retrieval-augmented generation, consolidated knowledge becomes
part of the model itself - available at inference time with no retrieval step and
no context budget cost.

The cycle: knowledge is written to the source files that GroundCortex is configured
to watch, then consolidation is triggered. GroundCortex reads the files, 'bakes' them
into an adapter, and immediately hot-swaps it into the inference server. Subsequent
queries are answered by a model that knows the new content - not because it was
retrieved, but because it was trained.

Consolidation is non-destructive. Every run produces a new versioned adapter;
previous versions accumulate on disk and can be restored at any time.

Use the available GroundCortex tools to trigger and monitor this cycle. Refer to
each tool's description for when and how to call it.
```

Adjust the wording to fit your agent's persona or instruction style - the key facts to preserve are the weights-not-retrieval distinction, the source files → consolidation → hot-swap cycle, and the non-destructive versioning.

---

## Ingestion Sources

GroundCortex reads from any source that produces Markdown or plain text - agent memory files, internal wikis, research notes, product specifications, team conventions, regulatory documents, or anything else that can be written down. Two source types are supported, configured independently and usable simultaneously.

### Local File Paths

Set `GROUNDCORTEX_SOURCE_PATHS` to a comma-separated list of file paths:

```bash
GROUNDCORTEX_SOURCE_PATHS=/home/alice/.groundmemory/default/AGENTS.md,/home/alice/notes/project.md
```

Supported file types: `.md`, `.txt`, `.json`. The adapter reads each file's full content, computes a SHA-256 hash, and compares it to the stored hash. Files whose content hasn't changed since the last run are skipped entirely.

Paths support `~` expansion. Relative paths are resolved from the working directory.

### Remote URLs

Set `GROUNDCORTEX_REMOTE_SOURCE_URLS` to a comma-separated list of HTTP URLs that serve plain file content:

```bash
GROUNDCORTEX_REMOTE_SOURCE_URLS=http://192.168.1.50:8080/AGENTS.md,http://192.168.1.50:8080/notes.md
```

Each URL is fetched with an HTTP GET. The response body is treated identically to a local file - the same SHA-256 hash check and section parsing apply. The URL is used as the source identifier in the database.

An optional bearer token can be set for all remote URLs:

```bash
GROUNDCORTEX_REMOTE_SOURCE_API_KEY=your-secret-token
# Sent as: Authorization: Bearer your-secret-token
```

Any HTTP server that serves file content works: a notes server, a static file host, or a plain nginx serving a directory.

### GroundMemory as a Source

[GroundMemory](https://github.com/huss-mo/GroundMemory) is a session-level memory system for AI agents - it persists agent context, user preferences, and daily logs as structured Markdown files on disk. It is a natural pairing with GroundCortex: GroundMemory produces the files, GroundCortex consumes them. This section uses it as a concrete example of a local file source; the same approach applies to any Markdown files on disk.

GroundMemory stores its workspace files as Markdown on disk. GroundCortex reads those files directly, with no special integration required - they are plain text files like any other source.

**Same machine (local paths)**

Point `GROUNDCORTEX_SOURCE_PATHS` at GroundMemory's workspace directory. For a default GroundMemory Docker install, workspace data is at `./data/default/` relative to GroundMemory's project root:

```bash
GROUNDCORTEX_SOURCE_PATHS=/path/to/groundmemory/data/default/AGENTS.md
```

**Docker Compose (both services containerized)**

Mount GroundMemory's data directory into the GroundCortex container as a read-only volume. In `docker-compose.yml`, under the `groundcortex` service:

```yaml
volumes:
  - /path/to/groundmemory/data:/groundmemory:ro
```

Then in `.env`:

```bash
GROUNDCORTEX_SOURCE_PATHS=/groundmemory/default/AGENTS.md
```

**Relationship between the two systems**

GroundMemory and GroundCortex operate at different timescales. GroundMemory is session-scoped: it gives an agent structured, searchable notes that are retrieved within a session and discarded when it ends. GroundCortex is permanent: it takes those same files and trains them into the model's weights, where they remain across every future session without any retrieval step.

The two are not redundant. GroundMemory handles the active working layer - rapidly changing notes, daily logs, real-time context. GroundCortex handles weight-level internalization - knowledge, behavioral patterns, conventions, or any structured content worth baking into the model permanently, so no retrieval step is needed to access it. Running them side by side means an agent benefits from both: immediate access to current context and a model that has already absorbed the accumulated history.

For a complete end-to-end example, see `examples/run_pipeline.py`.

### Source File Format

GroundCortex splits source content into experiences using a three-stage cascade. Each stage feeds the next, so even a headingless wall of text gets properly chunked.

**Stage 1 - Heading split** (`SECTION_DEPTH`, default `3`)

Content is split on Markdown headings up to the configured depth (`#`, `##`, `###` for depth 3). Each heading and its body become one block. The full ancestor heading chain is tracked and prepended to every downstream chunk so the Q&A generator has structural context.

Files with no headings produce one block containing the full content.

**Stage 2 - Paragraph split** (`PARAGRAPH_SPLIT_ENABLED`, default `true`)

Each heading block is further split on `PARAGRAPH_SPLITTER` (default: blank line `\n\n`). Paragraphs shorter than `PARAGRAPH_MIN_CHARS` (default: 25) are discarded - they're typically noise. The heading chain is prepended to each paragraph chunk.

A fact like *"the owner hates long sentences"* (31 chars) survives the default threshold. Set `PARAGRAPH_MIN_CHARS=0` to keep everything regardless of length.

**Stage 3 - Word split** (`WORD_SPLIT_ENABLED`, default `true`)

Paragraphs longer than `WORD_SPLIT_SIZE` words (default: 50) are split into overlapping chunks. `WORD_SPLIT_OVERLAP` (default: 5) words are shared between adjacent chunks to preserve context at boundaries. The heading chain is prepended to each chunk.

```markdown
## Regulatory Update - May 2026
All data retention periods were reduced to 90 days following the revised compliance policy.
This affects all user records stored before the cutoff date.

## Architecture Decision
The inference layer uses PEFT multi-adapter hot-swap. Adapters are never stacked on each other.
```

The two sections above each produce one experience (short paragraphs, no word-splitting needed). A 500-word section would produce multiple overlapping experiences, all carrying the heading context.

---

## The Consolidation Pipeline

Consolidation is the end-to-end process that turns source file content into a trained LoRA adapter serving inference. It is called the same way regardless of whether it was triggered by the cron scheduler or the `trigger_consolidation` MCP tool - both paths call the same function.

### Change Detection

Every source file (local or remote) has a SHA-256 hash of its full content stored in the `source_files` table. On each consolidation run:

- **Hash unchanged** → the file is skipped. No database writes occur.
- **Hash changed or new file** → all previous experiences from that source are marked `superseded`, the file is re-parsed in full, and new `pending` experiences are created.

The entire file is treated as a new snapshot when it changes. Section-level diffing is intentionally avoided: it is complex, error-prone, and unnecessary because the new LoRA is always trained on the full current knowledge state anyway.

### Experience Lifecycle

Each parsed section of a source file becomes one *experience* row in the database:

| Status | Meaning | Included in training? |
|---|---|---|
| `pending` | New content not yet in any LoRA | Yes |
| `trained` | Included in at least one completed LoRA; still current | Yes |
| `superseded` | Source file changed; this content is stale | No |

When a source file changes, all its previous experiences become `superseded` regardless of whether individual sections changed. The new snapshot creates fresh `pending` experiences that are then trained on alongside the still-current `trained` experiences from unchanged files.

### Training Scope

Training scope = all experiences with status `pending` or `trained`.

This means every LoRA adapter is trained on the complete current knowledge state, not just the delta. An adapter trained on version 3 of a file knows everything version 2 knew plus the new content - by default there is no incremental stacking. This keeps each adapter self-contained and avoids conflicts between successive training runs. (Optional stacking on earlier adapters is described in [Adapter Stacking](#adapter-stacking).)

Each `trained` experience contributes its full set of training examples to every run - the same examples it was first trained on (see [Example Generation](#example-generation)) - so knowledge from earlier runs is trained exactly as strongly as new knowledge. Held-out validation probes are never part of the training set.

The scope is chosen by a *scope strategy* (`groundcortex/pipeline/scope.py`). The default strategy is the rule above. When the [Consolidation Controller](#consolidation-controller) is enabled, it supplies an explicit subset of experience ids instead; see [Training Scope and De-consolidation](#training-scope-and-de-consolidation).

**Early exit:** if there are no `pending` experiences (all sources unchanged since the last run), consolidation exits immediately without training. A `skipped` status is returned and no training run record is created.

### Regularization

Every training run mixes in 19 general-knowledge Q&A pairs from `groundcortex/static/regularization.json`. These are never sourced from memory files and are always included.

Without regularization, fine-tuning on domain-specific content would push all gradient updates toward those facts, causing the model to catastrophically forget general language capabilities. The regularization examples counteract this by keeping general Q&A alive in the gradient signal during training.

This is not a workaround - it is a hard requirement. The original hypothesis test (`examples/hypothesis.py`) demonstrated that removing regularization causes the model to lose the ability to answer unrelated questions, even while correctly recalling the injected facts.

### Example Generation

Each experience is expanded into 5 training Q&A pairs using `ExampleGenerator`. The generator sends the raw content to the base model with a few-shot prompt instructing it to produce 5 diverse question-answer pairs as a JSON array:

```
System: You generate training question-answer pairs from factual content.
        Given a passage, output exactly 5 diverse Q&A pairs as a JSON array.
        Vary the phrasing, angle, and approach across questions...

Few-shot examples: [2 neutral examples embedded in the message history]

User: Content: <experience.raw_content>
      Output:
```

The **base model** is always used for this step, never the active LoRA adapter. Using the LoRA would risk circular reinforcement: the adapter's existing baked-in knowledge could influence how new training pairs are phrased, subtly biasing successive training runs. The base model has no such history.

If the LLM call fails or returns unparseable output, `ExampleGenerator` falls back to 5 static template pairs derived from the raw content. This ensures training always has examples to work with regardless of model availability.

Multiple phrasings of the same fact are critical: a model trained on a single phrasing often fails to recall the fact when the question is worded differently. Five variants give enough coverage to generalize.

Generated training examples are saved to the `training_examples` table and reused in subsequent runs for experiences that are already `trained`. Only `pending` experiences generate new rows - this avoids regenerating examples for content that hasn't changed.

For each `trained` experience, a run reloads every training row written for it by the most recent run that trained it, and re-saves them under the current run's id. An unchanged experience is therefore trained on the identical set of examples in every run. Rows are selected as follows:

- **Training vs. validation:** rows with `variant = "validation"` are the held-out probes used by the [Quality Gate](#quality-gate). They are always excluded, so a probe is never trained on, and a run that stored only a probe for an experience does not count as having trained it.
- **Most recent run:** each row's `run_id` is the sweep that wrote it (or, for databases created before sweeps, the training run). Runs are ordered by that record's `created_at`; insertion order breaks ties and ranks any run id found in neither table.

### Quality Gate

After training completes, the new adapter is evaluated before it is hot-swapped into the
inference server. Two checks run in sequence:

**Recall check**

For each experience in the training scope, one held-out validation example is generated at
consolidation time (stored in `training_examples` with `variant="validation"`). It is generated
once, in the first run that sees the experience, and reused by every later evaluation. These use
different phrasing and a different angle from the training examples - reasoning, scenario, or
implication questions rather than direct recall. Validation examples are never included in any
run's training set, so recall measures genuine generalization rather than memorization of the
probe. Up to `EVAL_MAX_PROBES` examples are sampled
and run through the adapter. Each answer is scored by a 3-tier judge:

1. Verbatim substring match - cheapest, no model call.
2. Content-word coverage - all significant words from the expected answer appear in the response.
3. LLM fallback - the base model is asked a yes/no question about the response. How this
   tier behaves depends on `JUDGE_MODE`:
   - `strict` (default) - the base model is consulted only when the response already contains
     at least half of the expected answer's significant words; otherwise the probe fails without
     a model call. The base model is asked whether the response states the expected answer, and
     to answer no if it gives a different value, name, number or place.
   - `lenient` - the base model is always consulted and asked whether the two answers convey
     equivalent or similar information. This is the behaviour of earlier releases. Small base
     models tend to answer yes even to wrong answers, so `lenient` can overstate `recall_pct`
     and let adapters through the quality gate that do not actually recall the facts.

`recall_pct = passed / total_probes`. Passes when `recall_pct ≥ EVAL_VALIDATION_THRESHOLD`.

**Sanity check (catastrophic forgetting detection)**

All 19 questions from `groundcortex/static/regularization.json` are run through both the base
model and the adapter. The base model is then used as a judge to rate the adapter's answer
quality vs the base on a 1–5 scale. The raw scores are averaged and divided by 5 to produce
`sanity_pct`. Passes when `sanity_pct ≥ EVAL_SANITY_THRESHOLD`.

**Outcome**

| Condition | Status | Hot-swapped? |
|---|---|---|
| Both checks pass | `complete` | Yes |
| Either check fails | `no-pass` | No - adapter saved on disk but not activated |

A `no-pass` adapter can still be loaded manually with `--switch <version> --force` (CLI) or
`switch_adapter(version_id, force=True)` (MCP). Set `EVAL_ENABLED=false` to skip evaluation
entirely and treat all trained adapters as `complete`.

**Per-experience eval log**

Besides the aggregate `recall_pct` / `sanity_pct` (unchanged), every recall probe of the
adapter that is registered for a run is logged to the `experience_evals` table:

| Column | Meaning |
|---|---|
| `run_id` | `training_runs.id` of the adapter that was evaluated |
| `experience_id` | Experience the probe belongs to |
| `probe_variant` | Variant of the probe example (`validation`) |
| `passed` | Verdict of the 3-tier judge (0/1), under the configured `JUDGE_MODE` |
| `score` | Graded recall: `1.0` for a verbatim match, else the fraction of the expected answer's content words found in the response |
| `ts` | ISO 8601 UTC time the row was written |

In a multi-trial sweep only the winning trial's probes are logged. Probes are sampled (up to
`EVAL_MAX_PROBES`), so an experience is not necessarily probed on every run. Joined over
runs through the experience's `chunk_uid` (see [Control Metadata](#control-metadata)),
the rows give per-fact forgetting curves. Nothing is logged when `EVAL_ENABLED=false`.

### Training Hyperparameters

The hyperparameters below are the values validated by `examples/hypothesis.py`. They are exposed as config options but their defaults should not be changed without re-running the validation experiment.

| Hyperparameter | Default | Why |
|---|---|---|
| `rank` | 32 | Rank 16 produced 0/5 recall on the hypothesis test. Rank 32 resolved it by giving the adapter enough capacity to override strong pretrained priors. |
| `alpha` | 64 | `alpha = 2 × rank` is the standard convention; keeps effective LoRA scaling at 2×. |
| `learning_rate` | 5e-4 | Slightly aggressive vs the typical 3e-4 - required to overcome deeply encoded pretrained priors. |
| `epochs` | 25 | With a small dataset (~34 examples) and effective batch size 4, 3 epochs gave 15 gradient steps (0/5 recall). 25 epochs gives ~225 steps (5/5 recall). |
| `batch_size` | 2 | Per-device batch size. Effective batch size = `batch_size × gradient_accumulation`. |
| `gradient_accumulation` | 2 | Gradient accumulation steps. Effective batch size = `2 × 2 = 4`. Validated minimum for the default 2B model; increase if memory allows, decrease if OOM. |

### Hyperparameter Sweep

When training params vary with dataset size and content type, GroundCortex can automatically search for the best combination. Setting any training parameter to a JSON array in `.env` triggers a cartesian-product sweep; single scalar values produce a sweep of one trial (the same code path always runs).

**Single run (default):**
```
GROUNDCORTEX_LEARNING_RATE=1e-5
GROUNDCORTEX_EPOCHS=15
```

**Sweep over two learning rates:**
```
GROUNDCORTEX_LEARNING_RATE=[1e-5, 5e-6]
GROUNDCORTEX_EPOCHS=15
```

**Full cartesian product (6 trials):**
```
GROUNDCORTEX_LEARNING_RATE=[5e-5, 1e-5]
GROUNDCORTEX_EPOCHS=[10, 15, 20]
```

**Sweepable parameters:** `learning_rate`, `epochs`, `rank`, `alpha`, `batch_size`, `gradient_accumulation`, `num_lora_layers`.

**How the winner is selected:** trials are ranked by recall (primary) and sanity (secondary). The highest-scoring completed trial wins. The winner is added to `training_runs` as the next `v<N>` version and activated only if it passed the quality gate. Trials that raised an exception are marked `failed` and skipped; the sweep continues with remaining trials.

**Non-winning adapters** are deleted from disk once the sweep completes, keeping only the winner.

**Resume after crash:** if the server dies mid-sweep, `--train` resumes from the next untried trial. Trials that completed training but not evaluation (`evaluating` status) resume from the evaluation step without retraining.

**Run time:** each trial takes approximately as long as a regular `--train` call. A sweep of N trials takes roughly N × that duration. Eval-only resumes are faster since training is skipped.

### Cleaning Up

```bash
groundcortex --clean
```

Removes orphaned adapter directories and marks stuck DB records as failed. The server **must be stopped** before running `--clean`. This is useful after a crash or interrupted sweep leaves partial state on disk.

**Marked failed:** training runs stuck in `training` or `evaluating`, sweep trials stuck in `running`, and unfinished sweeps. An unfinished sweep is therefore not resumed by a later `--train`; the next `--train` starts a new sweep.

**Removed from disk:**
- directories of `failed` and `deleted` adapters;
- directories of sweep trials that did not become an adapter: losing trials, failed trials and trials of interrupted sweeps.

**Kept on disk:**
- the directory of every adapter that is not `failed` or `deleted` (every `complete` and `no-pass` adapter shown by `--list`). A sweep's winning trial becomes the adapter, in the same directory, so it is kept;
- the active adapter's directory, whatever its status;
- directories of adapters that another adapter is stacked on (see [Adapter Stacking](#adapter-stacking)), even if they are deleted. `--clean` lists them as kept.

`--clean` prints the number of directories it removed and the number of trial directories it kept because they belong to an adapter.

### Adapter Stacking

By default (`GROUNDCORTEX_ADAPTER_STACK_DEPTH=0`) every adapter is trained, and served, over the base model only. Knowledge that is not in a run's training scope is therefore not in the new adapter.

With a stack depth `d >= 1`, each new adapter is trained on top of up to the last `d` previous adapters, which are loaded underneath it **frozen** (they are not trained further). The new adapter's stack is the active adapter's own stack plus the active adapter, keeping the last `d` entries; with no active adapter the stack is empty. With depth 2:

| Adapter | Trained on (stack) | Served as |
|---|---|---|
| A1 | *(empty)* | base + A1 |
| A2 | A1 | base + A1 + A2 |
| A3 | A1, A2 | base + A1 + A2 + A3 |
| A4 | A2, A3 | base + A2 + A3 + A4 |

An adapter is always loaded with exactly the stack it was trained on, so it is served the way it was trained. Each `training_runs` row records `stack_depth` (the setting used) and `adapter_stack` (the stacked run ids, oldest first). All trials of a [sweep](#hyperparameter-sweep) share the same stack, and the winner records it.

```env
GROUNDCORTEX_ADAPTER_STACK_DEPTH=1
```

**Depth must match.** An adapter can only be loaded while `GROUNDCORTEX_ADAPTER_STACK_DEPTH` equals the depth it was trained with (the recorded depth, not the length of its stack: the first adapter at depth 2 has an empty stack but still needs depth 2). This applies to every load: server startup, `--switch` / `switch_adapter`, the quality gate, and resuming an interrupted sweep. For example:

```
Adapter v4 was trained with GROUNDCORTEX_ADAPTER_STACK_DEPTH=2, but the current setting is 0. Set it back to 2, or activate an adapter trained with depth 0.
```

If the active adapter does not match the setting, the server **refuses to start** with this message rather than silently serving the base model. Set the depth back, or switch to `base` (`groundcortex --switch base` works offline) or to an adapter trained with the current depth. Existing adapters from before this setting existed are recorded as depth 0.

**Stack members are protected.** Loading an adapter whose stack member is deleted or missing on disk fails with an error naming the member. `--delete` refuses to delete an adapter that is in the stack of another (non-deleted) adapter and lists the dependents; `--clean` keeps such directories.

**Backend support.** Stacking is implemented on the MLX backend (macOS with `GROUNDCORTEX_USE_QLORA=true`). The stacked adapters' low-rank updates are applied as separate frozen layers; they are never merged into the quantized base weights, and base-model generation (used by the quality gate and example generation) bypasses all of them. On the PEFT backend a depth above 0 is rejected at startup.

**Cost.** Each stacked adapter adds its low-rank update to every forward pass, so training and generation become slightly slower and use slightly more memory as the depth grows.

#### Stack anchoring

A new adapter trained on top of frozen adapters can still override what they hold: its own update is added to theirs, and training only checks the new adapter's scope. Stack anchoring (experimental, off by default) adds a penalty for changing the frozen stack's answers on knowledge outside the current scope:

```env
GROUNDCORTEX_ADAPTER_STACK_DEPTH=1
GROUNDCORTEX_STACK_ANCHOR_WEIGHT=1
```

With a weight `w > 0` and a non-empty stack:

- **Anchor examples.** One per fact the frozen stack holds, matched by `chunk_uid` (the hash of the chunk text) rather than by experience id, because re-ingesting a changed file gives every chunk of it a new experience id. A fact in the lineage (`training_runs.experience_ids`) of a frozen stack member is anchored only when (1) its `chunk_uid` is still carried by a current (pending or trained) experience, i.e. the fact still exists unchanged, and (2) no experience in the current training scope carries that `chunk_uid`. Facts in the current scope, under any experience id, are not anchored; they are trained as usual. An edited fact (its `chunk_uid` is gone) or a deleted fact is never anchored: the old version no longer applies. Each `chunk_uid` is anchored once across all stack members. The anchor is the frozen experience's own primary training Q&A: the first training row of the most recent run that trained it. Held-out validation probes are never used.
- **Teacher.** Before training, the model is loaded as base + frozen stack (no new adapter yet) and its next-token distributions on each anchor's answer tokens are recorded once.
- **Loss.** Every training step adds `w * KL(teacher || model)`, averaged over the answer tokens of one anchor batch, to the usual cross-entropy. Anchor batches have the training batch size and are used in a fixed cycle, one batch per step.
- **Logs.** The training output prints `Anchor step N: KL x, CE y` for every step, and each report line reads `Iter N: Train loss <cross-entropy>, Anchor KL <mean KL>, Total loss <cross-entropy + w * KL>, ...`. The run's `hyperparams` record `stack_anchor_weight`.

The weight is ignored at depth 0, when there is no frozen stack yet, and when no fact the stack holds qualifies (each is in the current scope, edited or deleted); training is then exactly as without anchoring. MLX backend only.

**Cost.** One extra forward and backward pass over an anchor batch per step, plus the recorded distributions in memory (answer tokens x vocabulary size, float32).

#### Standalone rehearsal

When a fact the frozen stack already holds is trained again (it is in the current scope), the frozen adapters already answer it, so its training loss starts near zero and the new adapter learns little for it. Once the older adapters leave the stack, the fact can be lost. Standalone rehearsal (experimental, off by default) trains such facts with the frozen stack switched off, so the new adapter has to answer them by itself:

```env
GROUNDCORTEX_ADAPTER_STACK_DEPTH=1
GROUNDCORTEX_STACK_REHEARSE_STANDALONE=true
```

With the setting on and a non-empty stack:

- **Rehearsal examples.** The training rows of every experience in the current training scope whose `chunk_uid` is carried by an experience in the lineage of a frozen stack member and is still current (pending or trained). This is the complement of the anchor rule: anchored = held by the stack and not in scope; rehearsed = held by the stack and in scope. Facts are matched by `chunk_uid`, so a fact re-ingested unchanged under a new experience id is still rehearsed, and an edited fact is trained as new. Regularization rows and other in-scope rows form the new pool; held-out validation probes are never trained.
- **Batches.** The total number of training steps is unchanged. Every batch comes from one pool only; the pool of each step follows a fixed schedule proportional to the pool sizes (with `r` rehearsal rows out of `N`, the first `i` steps hold `floor(i * r / N)` rehearsal batches). A pool smaller than the batch size is repeated to fill its batches.
- **Loss.** Rehearsal batches: cross-entropy with the frozen stack off. New batches: cross-entropy with the stack on, as without this setting. With stack anchoring on, the KL term is added on every step and is always computed with the stack on.
- **Logs.** The training output prints `Step N [rehearsal|new]: CE y` for every step (`, KL x` appended with stack anchoring), and each report line gives the mean cross-entropy of rehearsal and of new batches separately: `Iter N: Train loss <mean CE>, Rehearsal CE <mean> (k batch(es)), New CE <mean> (k batch(es)), ...`. The trainer's hyperparameter snapshot records `stack_rehearse_standalone: true`.

The setting is ignored at depth 0, when there is no frozen stack yet, and when no in-scope fact is held by the stack; training is then exactly as without it. MLX backend only.

**Cost.** None beyond stack anchoring's when both are on: a rehearsal batch takes the same forward and backward pass as any other batch.

---

## Consolidation Controller

The consolidation controller decides, on every consolidation run, **which experiences are trained into the new adapter**. It routes each experience (into the weights, to retrieval, to both, or nowhere) and prioritizes the weight candidates under a budget. It combines two signals:

- **Surprise** - computed locally: how poorly the model currently being served predicts the experience's held-out validation answer.
- **Usage** - how often the fast store's search actually retrieves the text, read over HTTP from a usage feed (`signals.json`, schema `signals-v1`) such as the one [GroundMemory](https://github.com/huss-mo/GroundMemory) publishes.

In a complementary-learning-systems setup, GroundCortex is the slow store (weights) and the retrieval memory is the fast store. The controller is the only part of GroundCortex that knows about the fast store: everything it needs (feed client, chunk-identity constants, replica chunker, attribution, policy) lives in one module, `groundcortex/controller.py`. The two systems may run on different machines; the only channel between them is HTTP.

### Enabling the Controller

The controller is **off by default**. While `GROUNDCORTEX_CONTROLLER__ENABLED=false`, the module is never imported, no feed is fetched, nothing is routed or prioritized, and consolidation trains on all `pending` + `trained` experiences exactly as described in [Training Scope](#training-scope). All other `GROUNDCORTEX_CONTROLLER__*` settings are inert.

```env
GROUNDCORTEX_CONTROLLER__ENABLED=true
GROUNDCORTEX_CONTROLLER__FEED_BASE_URL=http://192.168.1.50:4292
GROUNDCORTEX_CONTROLLER__FEED_TOKEN=your-file-server-token
GROUNDCORTEX_CONTROLLER__FEED_WORKSPACE=default
```

The controller settings form their own group: every variable starts with `GROUNDCORTEX_CONTROLLER__` (double underscore), while all other settings remain flat `GROUNDCORTEX_*` variables.

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_CONTROLLER__ENABLED` | Turn the controller on. | `false` |
| `GROUNDCORTEX_CONTROLLER__FEED_BASE_URL` | Base URL of the fast store's file server. The feed is read from `<FEED_BASE_URL>/<FEED_WORKSPACE>/signals.json`. Empty = no usage (surprise only). | *(empty)* |
| `GROUNDCORTEX_CONTROLLER__FEED_TOKEN` | Bearer token sent with the feed request (`Authorization: Bearer ...`). | *(empty)* |
| `GROUNDCORTEX_CONTROLLER__FEED_WORKSPACE` | Workspace name in the feed URL; the feed's `workspace` field must match it. | `default` |
| `GROUNDCORTEX_CONTROLLER__FEED_TIMEOUT` | HTTP timeout for the feed request, seconds. | `10` |
| `GROUNDCORTEX_CONTROLLER__FEED_MAX_AGE` | A feed whose `generated_at` is older than this many seconds is treated as absent. | `86400` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_TOKENS` | Replica chunker: maximum tokens per chunk. Must equal the fast store's setting. | `400` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_OVERLAP` | Replica chunker: overlap tokens carried into the next chunk. Must equal the fast store's setting. | `80` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_TOKENIZER` | Replica tokenizer: `len4` (`max(1, len(s) // 4)`) or `tiktoken` (cl100k_base; needs the optional `tiktoken` package, which GroundCortex does not install). Must match the fast store's tokenizer. | `len4` |
| `GROUNDCORTEX_CONTROLLER__ALPHA_SURPRISE` | Weight of surprise in the priority. | `1.0` |
| `GROUNDCORTEX_CONTROLLER__BETA_IMPORTANCE` | Weight of usage importance in the priority. | `1.0` |
| `GROUNDCORTEX_CONTROLLER__GAMMA_FORGETTING` | Weight of forgetting risk in the priority. | `1.0` |
| `GROUNDCORTEX_CONTROLLER__BUDGET_K` | Maximum number of weight candidates selected by priority per run (rehearsal items come on top). | `50` |
| `GROUNDCORTEX_CONTROLLER__MATURATION_CYCLES` | Consolidation cycles an experience's exact text must have existed before it may enter the weights. `0` disables the gate. | `1` |
| `GROUNDCORTEX_CONTROLLER__VOLATILITY_WINDOW` | Number of consolidation cycles (the current one included) during which an in-place edit of a fact counts toward its volatility. | `3` |
| `GROUNDCORTEX_CONTROLLER__VOLATILITY_MIN_EDITS` | A fact edited at least this many times within the window is volatile and routed to retrieval. `0` disables volatility. | `2` |
| `GROUNDCORTEX_CONTROLLER__MIN_ACCESS_COUNT` | Retrieval count at which an experience counts as frequently used. | `2` |
| `GROUNDCORTEX_CONTROLLER__SR_INITIAL_INTERVAL` | Spaced repetition: first review interval, days. | `1.0` |
| `GROUNDCORTEX_CONTROLLER__SR_EASE` | Spaced repetition: interval growth factor per successful consolidation. | `2.5` |
| `GROUNDCORTEX_CONTROLLER__SR_MAX_INTERVAL` | Spaced repetition: longest review interval, days. | `30.0` |

The training hyperparameters are not affected by the controller.

### What a Controlled Run Does

The controller plugs into the run at a single point - after ingestion, before the training dataset is built. Ingestion, example generation, training, the quality gate and the hot-swap are unchanged. For each run:

1. **Feed.** Fetch the usage feed and apply the [fingerprint gate](#chunk-identity-and-fingerprint). Any problem means *usage absent*.
2. **Attribution** (only when usage is present). Re-read each source, rebuild the fast store's chunks in memory with the [replica chunker](#replica-chunker), and give every experience the usage of its home chunk ([Usage Attribution](#usage-attribution)).
3. **Surprise.** Score every current experience with the [surprise probe](#surprise-probe).
4. **Churn.** Measure each fact's uid age and recent in-place edits ([Maturation and Volatility](#maturation-and-volatility)).
5. **Routing and maturation.** Route each experience to `weights`, `retrieve`, `both` or `discard` ([Routing](#routing)), and hold back weight candidates whose text is too new.
6. **Prioritization.** Rank the weight candidates, take the top `BUDGET_K` and add the spaced-repetition rehearsal set ([Prioritization and Spaced Repetition](#prioritization-and-spaced-repetition)).
7. **Scope.** Hand the selected ids to the training run, which trains on exactly those experiences plus the standard regularization examples.
8. **After the run.** When the new adapter passes the quality gate and is activated, update each trained experience's consolidation strength and review schedule.

Each decision is logged (`Controller decision {...}` lines, one JSON object per experience) and the routes, scores and schedules are stored in `experience_control` ([Control Metadata](#control-metadata)).

A missing, unreachable, stale or mismatched feed never blocks or fails a run: the run continues on surprise alone. Any unexpected controller error is logged and the run falls back to the default scope (all `pending` + `trained`).

**Cycles.** Every consolidation trigger (cron, MCP, `--train`) is a *cycle*, and the controller runs on every cycle - also when no source changed and nothing is pending - because maturation and volatility advance per cycle. A cycle trains only when there is something to change:

| Situation | Result |
|---|---|
| Pending experiences and a non-empty selection | Train (as without the controller) |
| Nothing pending, selection holds different texts than the active adapter | Train (for example, facts just matured or usage changed the ranking) |
| Nothing pending, selection holds exactly the active adapter's texts (compared by `chunk_uid`) | `status="skipped"`, `reason="scope_unchanged"` |
| Empty selection | `status="skipped"`, `reason="empty_scope"`; pending experiences stay pending |

Every skipped cycle is still recorded (a `sweeps` row without trials), so cycle counts advance. Each cycle runs the feed fetch and the surprise probe (forward passes only), so with the controller on a cron trigger costs a few seconds even when nothing trains.

### Usage Feed Contract

The feed is a JSON document served at `<FEED_BASE_URL>/<FEED_WORKSPACE>/signals.json`:

```json
{
  "schema_version": "signals-v1",
  "chunk_fingerprint": "7a142656ad3da7a25fa424b7202dc2c82edb4f760e2cd11687835e14ce8a252c",
  "generated_at": "2026-01-31T09:15:02Z",
  "workspace": "default",
  "chunks": [
    {
      "chunk_uid": "8cc1e32434d2363279dc5c3a7fd9e8e70b0b6bcacd4042b3edbe1da1413c8d69",
      "source": "default/MEMORY.md",
      "created_at": "2026-01-30T17:02:41Z",
      "retrieval_count": 3,
      "last_accessed_at": "2026-01-31T08:55:10Z",
      "source_revision_count": 2
    }
  ]
}
```

One record per search chunk of the fast store: `chunk_uid` identifies the chunk's text, `retrieval_count` counts search responses that returned it, `last_accessed_at` is the latest such response (or `null`), and `source_revision_count` counts content changes of its source file. `source_revision_count` is per file - every chunk of a file carries the same value - so the controller records it (in the decision log) as context only and never uses it for routing; volatility is measured per fact by GroundCortex itself ([Maturation and Volatility](#maturation-and-volatility)).

The feed is used only when all of the following hold; otherwise usage is treated as absent for the whole run:

- the request succeeds within `FEED_TIMEOUT` with HTTP 200 (a 401, 404, timeout or connection error means absent);
- the body is valid JSON with `schema_version = "signals-v1"` and well-formed chunk records;
- `workspace` equals `FEED_WORKSPACE`;
- `generated_at` is no older than `FEED_MAX_AGE`;
- the replica tokenizer can be loaded, and the feed's `chunk_fingerprint` equals the replica's fingerprint.

The controller only reads the feed; it never writes to the fast store.

### Chunk Identity and Fingerprint

These definitions are a contract shared with the fast store; both sides must produce byte-identical results.

**Canonicalization** - exactly two steps, nothing else (no stripping, whitespace collapsing or case folding):

```python
def canonicalize(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")   # line endings
    t = unicodedata.normalize("NFC", t)               # Unicode form
    return t

chunk_uid = hashlib.sha256(canonicalize(body).encode("utf-8")).hexdigest()
```

`canonicalize` and `chunk_uid` live in `groundcortex/identity.py`; ingestion also uses them for each experience's own identity ([Control Metadata](#control-metadata)).

**Reference document** - built in code (in `groundcortex/controller.py`), never pasted, because it contains one deliberate CRLF and the same accented letter in composed (U+00E9) and decomposed (U+0065 U+0301) form. It ends with a 22-line token-calibration section (`000 001 ... 009` to `210 ... 219`) on which the two tokenizers disagree. It is 1275 code points / 1277 UTF-8 bytes, SHA-256 `241daa808db445f08974976f3653a5583ac62f48102797306cf1aa8e45b0005e`.

**Fingerprint** - computed from chunker *output*, so it changes whenever the algorithm, its parameters or the tokenizer change the chunks:

```python
uids = [chunk_uid(c) for c in replica_chunks(REFERENCE_DOCUMENT, tokens, overlap, count)]
chunk_fingerprint = hashlib.sha256(json.dumps(uids, separators=(",", ":")).encode("utf-8")).hexdigest()
```

Values for `CHUNK_TOKENS=400` with the default overlap (`CHUNK_OVERLAP=80`) and with no overlap (`CHUNK_OVERLAP=0`):

| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | `CHUNK_TOKENIZER` | Chunks | `chunk_fingerprint` |
|---|---|---|---|
| 400 / 80 | `len4` | 5 | `7a142656ad3da7a25fa424b7202dc2c82edb4f760e2cd11687835e14ce8a252c` |
| 400 / 80 | `tiktoken` (cl100k_base) | 6 | `3fae38d07dc09d860a92e70803e9f3ca3407670ff928270269f2665587a78f36` |
| 400 / 0 | `len4` | 5 | `a68b5674369a41ca26be5365eeade0b726c5cc0f7e082081f9701e17e1ba608b` |
| 400 / 0 | `tiktoken` (cl100k_base) | 6 | `d72c3754a8eddb77394729b053b7b08b6e05bbc4a0cade23aee93e41ec042bd9` |

GroundMemory's Docker image counts tokens with `len4` (it has no `tiktoken`); a `pip install "groundmemory[local]"` uses cl100k_base. Set `CHUNK_TOKENIZER` to match, and `CHUNK_TOKENS` / `CHUNK_OVERLAP` to the fast store's chunking settings.

After changing GroundMemory's chunking settings, re-index it (`groundmemory --sync`) and rebuild the feed (`groundmemory --build-signals`) so its stored chunks and `chunk_fingerprint` use the new settings, and set the controller's `CHUNK_*` values to match. Until both sides agree, the fingerprint gate stays closed.

### Replica Chunker

The controller carries a replica of the fast store's search chunker (GroundMemory's "GM-Chunk Spec"), so that it can rebuild the exact chunks the feed reports on:

1. Split the text into lines, keeping line terminators (`str.splitlines(keepends=True)`). Token counts are taken per line, terminator included.
2. A line starting with `#` is a heading. Before a heading, a non-empty buffer is flushed.
3. Before a non-heading line that would push the buffer past `CHUNK_TOKENS`, the buffer is flushed.
4. A flush emits `"".join(buffer).strip()` (if non-empty), then keeps the buffer's trailing lines that fit within `CHUNK_OVERLAP` tokens (walking backwards, stopping at the first line that does not fit) as the start of the next chunk.
5. A single line longer than `CHUNK_TOKENS` flushes the buffer without carry and is cut into slices of `CHUNK_TOKENS * 4` characters, stepping by `(CHUNK_TOKENS - CHUNK_OVERLAP) * 4`; each slice (stripped) is its own chunk.
6. The remaining buffer is flushed at the end.

Source text is chunked after normalizing `\r\n` and `\r` to `\n`, as the fast store reads its files with universal newlines.

**Convergence.** Correctness is established by the fingerprint, not by reading code: the replica's fingerprint over the reference document must equal the feed's `chunk_fingerprint`. Until it does, the controller treats usage as absent and runs on surprise only, which is a valid operating mode. When the fast store changes its chunker, parameters or tokenizer, its fingerprint changes and the gate closes until the replica settings are aligned again.

### Usage Attribution

The fast store reports usage per search chunk (hundreds of tokens); GroundCortex trains on smaller *experiences* (heading → paragraph → ~50-word windows, with the heading chain prepended). Attribution maps each experience to its **home chunk**:

- For each source, the controller re-reads the current text and checks that its SHA-256 equals the hash stored at ingestion; a source that changed since ingestion (or cannot be read) gets no usage this run.
- The experience's **body** is recovered by re-running GroundCortex's own splitter over the same text: the split chunk *without* the prepended heading chain. Word windows are space-joined, so both the body and each replica chunk are canonicalized and whitespace-collapsed before a substring test.
- The home chunk is the **first** replica chunk (in document order) that contains the body. The overlap carry only repeats text at the start of *later* chunks, so the first containing chunk is where the experience appears as new content; later chunks that contain it only as carry are ignored. The experience inherits the home chunk's `retrieval_count` and `last_accessed_at`. (The decision log also reports `windows`, the number of chunks containing the experience.)
- Duplicate feed records for the same `chunk_uid` (identical text in two files) are combined with max / most recent.
- An experience contained in no chunk, or whose home chunk is absent from the feed, has *unknown* usage and is routed as in surprise-only mode.

**Usage is window-granular.** All experiences whose home is the same chunk share its usage; experiences within a window are distinguished by surprise and exactness, not by usage. A search hit on a later chunk that matched an experience's text only through the overlap carry is not credited to it.

**Effect of the fast store's overlap.** With a non-zero overlap (GroundMemory's default is 80 tokens), the carry repeats the end of each chunk at the start of the next, so with short entries a fact also appears in one or more later chunks. Two consequences follow: the fast store's search may return a later chunk that only carries the fact, and that hit is not credited to the fact's home chunk; and editing one entry changes the text - and therefore the `chunk_uid` and usage counters - of the later chunks that carry it, so their usage starts over. With an overlap of 0 there is no carry, and neither effect occurs.

**Ephemeral.** Replica chunks and the experience → chunk mapping are rebuilt in memory on every run and discarded afterwards. They are never written to the database: they are a pure function of the current source text and the replica settings, and any stored copy would go stale when the source changes. Only the resulting decisions persist.

### Surprise Probe

Surprise is the served model's **mean per-token negative log-likelihood (nats)** of an experience's held-out validation answer, given its validation question. The served model is the active adapter, or the base model when none is active. The probe is an internal function (no HTTP or MCP endpoint); it runs forward passes only and never trains.

- The question is wrapped in the chat template exactly as for generation (thinking off); only the answer tokens are scored.
- The validation pair is the one the quality gate uses (`training_examples`, `variant="validation"`). Experiences without one get it generated by the base model first and saved, so the curriculum reuses it.
- Both inference backends implement it (`answer_nll` on the PEFT and MLX inference managers). When no model is loaded, the backend lacks the method or scoring fails, surprise is `NULL` (unknown). In the priority, an unknown surprise is replaced by the mean of the known surprises of the run (0 if none is known).
- High surprise means the served model does not yet know the experience.

### Routing

Each experience is scored on three features:

- **Exactness** - the body contains digits, codes (`AB-12`), quoted or back-ticked strings, URLs or e-mail addresses.
- **Volatility** - the fact was edited in place at least `VOLATILITY_MIN_EDITS` times within the last `VOLATILITY_WINDOW` cycles ([Maturation and Volatility](#maturation-and-volatility)). Measured by GroundCortex, so it applies with or without usage.
- **Frequency** - `retrieval_count >= MIN_ACCESS_COUNT` (home chunk).

| Condition (first match) | Route |
|---|---|
| Volatile | `retrieve` |
| Usage unknown, exact | `both` |
| Usage unknown, not exact | `weights` |
| Exact and frequent | `both` |
| Exact | `retrieve` |
| Frequent | `weights` |
| Never retrieved (`retrieval_count = 0`) | `discard` |
| Otherwise | `retrieve` |

`weights` and `both` are weight candidates. `retrieve` leaves the knowledge to the fast store; `discard` marks never-used one-offs. Neither is trained. With usage unknown, every non-volatile experience stays a weight candidate and selection runs on surprise alone.

The policy is a class (`HeuristicPolicy`) with `route`, `importance` and `priority` methods and its thresholds and weights come from config, so a learned policy can replace it by implementing the same methods.

### Maturation and Volatility

Both are measured per fact, on the GroundCortex side, from how the fact's text identity (`chunk_uid`) changes across ingestion snapshots. The fast store's file-level revision count is not used: every chunk of a file shares it, so it cannot tell facts apart.

**uid age** - the number of consolidation [cycles](#what-a-controlled-run-does) started since the fact's exact text (`chunk_uid`) was first ingested. Editing a fact in place gives it new text, hence a new `chunk_uid` and an age of 0.

**Maturation.** A weight candidate may only enter the weights once its uid age is at least `MATURATION_CYCLES`. New and freshly edited facts wait in the fast store for that many cycles. Immature candidates keep their route; they are just not selected this cycle.

**In-place edits.** For each source, the controller replays GroundCortex's own ingestion history (every snapshot, including superseded experiences). Within a snapshot, each experience has a *slot*: its heading chain plus its position among the experiences under that same heading chain. Between two consecutive snapshots, a slot counts as **edited** when its `chunk_uid` changed, the old text no longer appears anywhere in the new snapshot, and the new text did not appear anywhere in the old one. Facts that only move (because an entry above them was deleted or inserted under the same heading) therefore do not count as edits, and neither do appended entries (they create new slots).

**Volatility.** A fact whose slot was edited at least `VOLATILITY_MIN_EDITS` times within the last `VOLATILITY_WINDOW` cycles (the current cycle included) is volatile and routed to `retrieve`: it is still changing, so it stays in the fast store. An edit stops counting `VOLATILITY_WINDOW` cycles after the cycle in which it was ingested. With the defaults (2 edits within 3 cycles), a single correction only resets maturation, while a fact that keeps being rewritten is kept out of the weights.

The decision log reports `uid_age`, `slot_edits` and `volatile` for every experience. Slots rely on heading chains being stable across edits: a fast-store edit that also rewrites the entry's heading (or changes how the body is split into experiences) breaks the link, and the edited fact is seen as a new fact (uid age 0, no edit counted).

### Prioritization and Spaced Repetition

```
priority = ALPHA_SURPRISE · surprise + BETA_IMPORTANCE · importance + GAMMA_FORGETTING · forgetting_risk
```

- **importance** = `ln(1 + retrieval_count)`, halved for every 30 days since `last_accessed_at`; `0` when usage is unknown.
- **forgetting_risk** = `1 - pass_rate · exp(-t / interval)`, where `t` is the number of days since the experience was last consolidated, `interval` its current review interval, and `pass_rate` the share of its last 3 recall probes that passed (`1` without probes). `0` for an experience that was never consolidated.

Selection = the top `BUDGET_K` mature weight candidates by priority, **plus** the rehearsal set: every mature weight candidate that has been consolidated before and whose `next_review_at` is due, whatever its rank.

After a run whose adapter passes the quality gate and is activated, each trained experience gets an SM-2 style update:

- no failed recall probe this run: `consolidation_strength += 1`; a failed probe: `consolidation_strength = 0`;
- `interval = min(SR_MAX_INTERVAL, SR_INITIAL_INTERVAL · SR_EASE^(strength - 1))` days (`SR_INITIAL_INTERVAL` at strength 0);
- `last_consolidated_at = now`, `next_review_at = now + interval`.

A `no-pass` adapter is not served, so it changes nothing. A review falling due takes effect at the next cycle. Because every adapter trains from base on its whole scope (with the default `GROUNDCORTEX_ADAPTER_STACK_DEPTH=0`), a due item that is already in the active adapter does not by itself cause retraining: when the selection's texts equal the active adapter's, the cycle is skipped (`scope_unchanged`).

### Training Scope and De-consolidation

With the controller enabled, the run trains on the selected experiences plus the standard regularization examples. Everything else in the pipeline is unchanged:

- Training examples are still generated and cached for **every** pending experience, selected or not, and every current experience still gets a validation example; all pending experiences become `trained` (processed) after the run. Disabling the controller later therefore finds a complete example cache.
- A selected experience that was trained before reuses all training examples of its most recent run (never its validation probe).
- The run's lineage (`training_runs.experience_ids`) lists exactly the selected experiences, and the selection is stored on the sweep (`sweeps.scope_ids`), so a resumed sweep trains on the same scope. The quality gate probes only the selected experiences.

**De-consolidation is intended.** Every adapter trains from the base model on its scope, so an experience that is not selected is simply absent from the new adapter. Routing an experience to `retrieve` or `discard`, or letting it fall outside the budget, removes it from the weights on the next run.

### Control Metadata

**`experiences.chunk_uid`** - each experience stores `chunk_uid` of its body: the split chunk *without* the prepended heading chain, canonicalized (line endings, NFC). The same fact therefore keeps the same identity when its file is re-ingested (and receives a new experience id), and when the file's line endings or Unicode form change; a changed heading does not change it. Existing rows are backfilled on startup by stripping the leading heading-chain lines from `raw_content`. It is the only stable per-experience identity stored.

**`experience_control`** - one row per experience id, written by the controller:

| Column | Meaning |
|---|---|
| `route` | `weights`, `retrieve`, `both` or `discard` (latest decision) |
| `importance` | Latest importance computed from known usage (default `0`) |
| `surprise` | Latest surprise in nats per token, `NULL` when unknown |
| `consolidation_strength` | SM-2 repetition strength (default `0`) |
| `last_consolidated_at` | ISO 8601 UTC time the experience was last trained into an activated adapter |
| `next_review_at` | ISO 8601 UTC time its next rehearsal is due |

When a re-ingested experience has no row yet, it inherits `consolidation_strength`, `last_consolidated_at` and `next_review_at` from the most recent row of any experience with the same `chunk_uid`. Recall history (`experience_evals`) is joined the same way.

All schema changes (`chunk_uid`, `experience_control`, `experience_evals`, `sweeps.scope_ids`) are idempotent migrations applied on startup; they add columns and tables only and keep all data.

### Abstraction Hook

Consolidation trains on experiences verbatim, expanded into the usual Q&A variants. `controller.abstract(experiences) -> experiences` is called on the selected experiences before they are handed to training; it returns its input unchanged. It is the place for future gist or schema extraction.

### Limitations

- Usage is window-granular: experiences sharing a home chunk share its usage ([Usage Attribution](#usage-attribution)).
- An experience whose body crosses a fast-store chunk boundary (for example a paragraph split between two chunks) matches no chunk and has unknown usage.
- Edit tracking relies on stable heading chains and positions ([Maturation and Volatility](#maturation-and-volatility)); an edit that also changes the entry's heading, or splits it into a different number of experiences, is seen as removing one fact and adding another.
- Appended corrections are not linked to the fact they correct; in-place edits are the supported way to revise a fact.

---

## Cron Scheduler

The cron scheduler automatically triggers consolidation on a configurable schedule. It runs in the same event loop as the MCP and inference servers.

**Enable/disable:**

```bash
GROUNDCORTEX_CRON_ENABLED=true    # default: true
GROUNDCORTEX_CRON_SCHEDULE=0 2 * * *  # default: 2 AM daily
```

The schedule uses standard cron expression syntax: `minute hour day month weekday`. Examples:

| Expression | Meaning |
|---|---|
| `0 2 * * *` | Every day at 2:00 AM (default) |
| `0 */6 * * *` | Every 6 hours |
| `30 6 * * 1` | Every Monday at 6:30 AM |
| `0 0 * * *` | Every day at midnight |

Set `GROUNDCORTEX_CRON_ENABLED=false` to disable the scheduler entirely and rely on manual `trigger_consolidation` calls (via MCP client or `examples/run_pipeline.py`).

Consolidation triggered by the scheduler records `trigger="cron"` in the training run. MCP-triggered runs record `trigger="mcp"`. Both are visible in `get_status`.

---

## MCP Server

The MCP server (port 4343 by default) exposes pipeline control tools to any MCP-compatible client. It uses the `streamable-http` transport.

### Client Configuration

```json
{
  "mcpServers": {
    "GroundCortex": {
      "url": "http://127.0.0.1:4343/mcp"
    }
  }
}
```

With an API key configured:

```json
{
  "mcpServers": {
    "GroundCortex": {
      "url": "http://127.0.0.1:4343/mcp",
      "headers": {
        "Authorization": "Bearer your-secret-token"
      }
    }
  }
}
```

For clients that use the `stdio` transport:

```json
{
  "mcpServers": {
    "GroundCortex": {
      "command": "npx",
      "args": [
        "mcp-remote@latest",
        "http://127.0.0.1:4343/mcp",
        "--allow-http"
      ]
    }
  }
}
```

### Tools Reference

**`trigger_consolidation`**

Runs the full consolidation pipeline: ingest all sources, train a new adapter if anything changed, hot-swap it in the inference server.

Returns:

| Field | Type | Description |
|---|---|---|
| `status` | string | `"complete"`, `"skipped"` (no pending), or `"failed"` |
| `message` | string | Human-readable summary |
| `version` | string | New adapter version (e.g. `"v3"`) - only present when `status="complete"` |
| `trigger` | string | `"mcp"` |

---

**`get_status`**

Returns the current state of the service.

| Field | Type | Description |
|---|---|---|
| `active_version` | string or null | Version ID of the currently active adapter |
| `model_name` | string | Currently configured base model |
| `loaded_adapters` | list[string] | All adapter versions currently loaded in memory |
| `last_run` | object or null | Details of the most recent training run |

`last_run` fields:

| Field | Type | Description |
|---|---|---|
| `version` | string | Adapter version (e.g. `"v2"`) |
| `status` | string | `"complete"`, `"training"`, or `"failed"` |
| `trigger` | string | `"mcp"` or `"cron"` |
| `created_at` | string | ISO datetime when the run started |
| `completed_at` | string or null | ISO datetime when the run finished |

---

**`list_adapters`**

Returns all successfully trained adapters in chronological order (oldest first), each with a pre-computed negative index. Use this before calling `switch_adapter` so the agent knows what versions exist.

| Field | Type | Description |
|---|---|---|
| `versions` | list | All complete adapters, oldest first |
| `total` | int | Number of complete adapters |
| `active_version` | string or null | Currently active version ID |

Each entry in `versions`:

| Field | Type | Description |
|---|---|---|
| `version` | string | Version name (e.g. `"v2"`) |
| `is_active` | bool | Whether this is the currently active adapter |
| `trigger` | string | `"mcp"` or `"cron"` |
| `created_at` | string | ISO datetime when the run started |
| `completed_at` | string or null | ISO datetime when training finished |
| `index` | int | Negative index for use with `switch_adapter` (`-1` = most recent) |
| `model_name` | string | Base model the adapter was trained on |

---

**`switch_adapter`**

Activates a previously trained adapter. The adapter is loaded into the inference manager if it is not already in memory.

Parameters:

| Parameter | Type | Description |
|---|---|---|
| `version_id` | string | Version name (e.g. `"v2"`) or negative index (`"-1"` = most recent, `"-2"` = one before, etc.) |
| `force` | bool | Default `false`. Set to `true` to allow loading a `no-pass` adapter that failed the quality gate. Negative indices also expand to include `no-pass` adapters when `force=true`. |

Returns:

| Field | Type | Description |
|---|---|---|
| `status` | string | `"ok"` or `"error"` |
| `active_version` | string | The now-active version - only present when `status="ok"` |
| `previous_version` | string or null | The previously active version - only present when `status="ok"` |
| `message` | string | Error description - only present when `status="error"`. For `no-pass` adapters includes recall and sanity percentages. |

Common error conditions: version not found; version exists but status is not `complete` or `no-pass`; index out of range; adapter was trained with a different `GROUNDCORTEX_ADAPTER_STACK_DEPTH`, or one of its stacked adapters is missing (HTTP 409 / `status="error"`, see [Adapter Stacking](#adapter-stacking)); training is currently in progress (when `OFFLOAD_DURING_TRAINING=true`, the model is temporarily unloaded and cannot load a new adapter); adapter has `no-pass` status and `force` is `false`; adapter was trained on a different base model (HTTP 409 / `status="error"` - `force` does not override this, as LoRA weight tensors are architecture-specific and physically cannot load across different base models).

### Controlling Tool Exposure

By default, all four tools are registered. Use `GROUNDCORTEX_MCP_EXPOSED_TOOLS` to restrict which tools your MCP client sees:

```bash
# Expose only status and version switching (no ability to trigger training)
GROUNDCORTEX_MCP_EXPOSED_TOOLS=get_status,switch_adapter

# Expose a single tool
GROUNDCORTEX_MCP_EXPOSED_TOOLS=get_status

# Expose all (default when unset or empty)
GROUNDCORTEX_MCP_EXPOSED_TOOLS=
```

This is useful for agents that should be able to query the model state but should not have the ability to trigger a long-running training job.

---

## Inference Server

The inference server (port 4344 by default) exposes the fine-tuned model as an OpenAI-compatible HTTP API. Any client that supports a `base_url` override - the OpenAI Python SDK, LiteLLM, LangChain, Open WebUI, Cursor, Claude Code, or a direct `httpx` call - can use it without modification.

### Endpoints

**`GET /v1/models`**

Returns all currently loaded adapters as a model list, following the OpenAI `/v1/models` schema. Each entry has an `id` field matching the adapter version name. The pseudo-model `"active"` always appears and routes requests to whichever adapter is currently active.

```bash
curl http://127.0.0.1:4344/v1/models
```

```json
{
  "object": "list",
  "data": [
    {"id": "active", "object": "model"},
    {"id": "v1", "object": "model", "is_active": false},
    {"id": "v2", "object": "model", "is_active": true}
  ]
}
```

**`POST /v1/chat/completions`**

Accepts an OpenAI-compatible chat completions request and returns a response. The `model` field controls which adapter handles the request:

- `"active"` (default) - use the currently active adapter.
- A specific version ID (e.g. `"v2"`) - switch to that adapter for this request.

```bash
curl http://127.0.0.1:4344/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "active",
    "messages": [{"role": "user", "content": "What are my current priorities?"}],
    "max_tokens": 256
  }'
```

Returns a standard OpenAI chat completion object with `id`, `object`, `choices`, and `usage` fields.

**Error responses:**

| Code | Condition |
|---|---|
| 503 | No inference manager initialized (server still loading model) |
| 503 | Training in progress and `GROUNDCORTEX_OFFLOAD_DURING_TRAINING=true` - model is temporarily unloaded |
| 503 | Model not ready (base model still loading) |
| 404 | `model` field specifies a version ID that is not loaded |
| 401 | API key configured but token missing or incorrect |

### Tool Calling

The endpoint supports OpenAI-compatible tool calling. Pass a `tools` array in the request and the
model will emit structured tool calls when appropriate. The response format follows the OpenAI
spec: `finish_reason` is `"tool_calls"`, `message.content` is `null`, and `message.tool_calls`
contains the calls.

```bash
curl http://127.0.0.1:4344/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-key" \
  -d '{
    "model": "active",
    "messages": [{"role": "user", "content": "What time is it?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_time",
        "description": "Returns the current time",
        "parameters": {"type": "object", "properties": {}}
      }
    }],
    "max_tokens": 256
  }'
```

Response when a tool is called:

```json
{
  "choices": [{
    "finish_reason": "tool_calls",
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_a1b2c3d4",
        "type": "function",
        "function": {"name": "get_time", "arguments": "{}"}
      }]
    }
  }]
}
```

**Multi-turn tool conversations** work by sending back a `role: "tool"` message with the result:

```json
{"role": "tool", "tool_call_id": "call_a1b2c3d4", "content": "14:32 UTC"}
```

**Model support:** Tool calling is supported for Qwen3 family models (including the default
`mlx-community/Qwen3.6-35B-A3B-4bit`). Other model families receive tool schemas via
`apply_chat_template` but their output is returned as plain text - the `tool_calls` field will
not be populated.

### Inference Parameters

The endpoint accepts standard OpenAI sampling parameters. Support depends on which backend is active:

| Parameter | Type | MLX (Apple Silicon) | Transformers (CUDA/CPU) | Notes |
|---|---|---|---|---|
| `temperature` | float | ✓ | ✓ | Values ≤ 0 are treated as greedy decoding |
| `max_tokens` | int | ✓ | ✓ | Defaults to 32768 when omitted |
| `top_p` | float | ✓ | ✓ | Nucleus sampling threshold |
| `top_k` | int | ✓ | ✓ | Top-K token candidates |
| `min_p` | float | ✓ | ✓ (transformers ≥ 4.45) | Minimum probability threshold |
| `repetition_penalty` | float | ✓ | ✓ | Values > 1.0 penalise repetition; requires mlx-lm ≥ 0.21 on MLX |
| `frequency_penalty` | float | ✗ silently ignored | ✓ (transformers ≥ 4.50) | Not supported by mlx-lm |
| `reasoning_effort` | string | ✓ | ✓ | `"none"` / `"low"` / `"medium"` / `"high"` - enables chain-of-thought for Qwen3 models |
| `enable_thinking` | bool | ✓ | ✓ | Direct override for thinking mode; also set by `reasoning_effort` |

**Notes:**

- Setting any of `top_p`, `top_k`, or `min_p` on the transformers path automatically enables stochastic sampling (`do_sample=True`) even if `temperature` is not provided.
- Parameters not listed above (e.g. `stream_options`, `presence_penalty`) are accepted by the server but silently dropped.

### Switching Adapters

Requesting a specific version ID in `POST /v1/chat/completions` activates that adapter for all subsequent requests - it is a persistent switch, not per-request routing.

```bash
# Switch to v1 for this request and all subsequent ones
curl http://127.0.0.1:4344/v1/chat/completions \
  -d '{"model": "v1", "messages": [...]}'

# Switch back to the latest via MCP
# call switch_adapter with version_id="v2"
```

To switch between adapters without making an inference call, use the `switch_adapter` MCP tool.

### Authentication

Set `GROUNDCORTEX_INFERENCE_API_KEY` to require a bearer token on every request. When unset (the default), the server accepts all requests with no authentication - appropriate for local use.

```bash
GROUNDCORTEX_INFERENCE_API_KEY=your-secret-token
```

Clients must then include:

```
Authorization: Bearer your-secret-token
```

### OpenAI SDK Usage

Point the OpenAI client at the GroundCortex inference server with `base_url`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:4344/v1",
    api_key="your-secret-token",  # or any non-empty string if no key is configured
)

response = client.chat.completions.create(
    model="active",
    messages=[{"role": "user", "content": "What are my current priorities?"}],
    max_tokens=256,
)
print(response.choices[0].message.content)
```

The same `base_url` override works with LiteLLM, LangChain's `ChatOpenAI`, and any other library that follows the OpenAI SDK conventions.

---

## Programmatic Usage

GroundCortex is normally operated via the cron scheduler and MCP client. A third option is driving the pipeline directly from Python over HTTP - useful for one-off runs, CI pipelines, or event-driven consolidation triggered by your own logic.

`examples/run_pipeline.py` demonstrates the full flow:

1. Call `get_status` to check the current state.
2. Call `trigger_consolidation` to ingest sources and train if needed.
3. Query the inference server for answers that should now come from the baked-in knowledge.

Both steps use plain `httpx` calls to the MCP and inference HTTP endpoints. No special SDK is required.

```bash
python examples/run_pipeline.py
```

---

## Architecture

### Architectural Layers

#### `config/` - Settings

`GroundCortexConfig` is a Pydantic Settings model (`groundcortex/config/__init__.py`). It reads from `~/.groundcortex/.env` and then `.env` in the working directory (cwd wins). All settings are validated on startup. `output_dir` is created automatically if it does not exist.

`_get_root_dir()` reads `GROUNDCORTEX_ROOT_DIR` directly from the OS environment before the Pydantic model loads - this is necessary to locate the `.env` file itself. `output_dir` and `buffer_db` default to `$ROOT_DIR/adapters` and `$ROOT_DIR/groundcortex.db` respectively when not set.

Field validators handle comma-separated list parsing for `source_paths`, `remote_source_urls`, and `mcp_exposed_tools` - this is how `.env` file values are split into Python lists. Environment variables set as OS env vars (not via `.env` file) must use JSON array format for list fields: `["path1","path2"]`.

#### `ingestion/` - Source Adapters

**`ingestion/base.py`**: `IngestionAdapter` ABC with a single `ingest()` method. Both adapters share the same parsing logic: compute SHA-256, compare against stored hash, skip if unchanged, otherwise supersede old experiences and create new pending ones.

**`ingestion/file_adapter.py`**: Reads files from `GROUNDCORTEX_SOURCE_PATHS`. Handles `~` expansion and supports `.md`, `.txt`, and `.json`.

**`ingestion/remote_adapter.py`**: Fetches content from `GROUNDCORTEX_REMOTE_SOURCE_URLS` via `httpx` GET. Applies an optional bearer token from `GROUNDCORTEX_REMOTE_SOURCE_API_KEY`. The response body passes through the same parsing logic as a local file.

#### `buffer/db.py` - Database

`Database` wraps a SQLite file with these tables:

| Table | Purpose |
|---|---|
| `source_files` | Tracks each source by path/URL with SHA-256 hash and last-seen timestamp |
| `experiences` | One row per parsed section per ingestion snapshot; status: `pending` / `trained` / `superseded`; `chunk_uid` = text identity of the section body |
| `training_runs` | One row per LoRA adapter; records version, trigger, hyperparams, metrics, status, model_name (base model the adapter was trained on), `stack_depth` / `adapter_stack` (see [Adapter Stacking](#adapter-stacking)), and which adapter is active |
| `training_examples` | Every Q&A example used by a run, linked to its experience and run: the training rows of each run (reused rows are re-saved under the new run's id) and each experience's held-out validation probe (`variant = "validation"`) |
| `sweeps` / `sweep_runs` | One row per consolidation run's hyperparameter sweep and per trial; `sweeps.scope_ids` holds an explicit training scope (`NULL` = default scope); `sweeps.stack_depth` / `sweeps.adapter_stack` hold the frozen stack shared by all trials |
| `experience_evals` | One row per recall probe of each registered adapter (see [Quality Gate](#quality-gate)) |
| `experience_control` | Controller decisions per experience (see [Control Metadata](#control-metadata)) |

Schema changes are applied as idempotent migrations on startup.

Version numbers are auto-incremented (`v1`, `v2`, …) based on `COUNT(*)` from `training_runs`.

#### `pipeline/models.py` - Data Models

Pydantic models shared across the pipeline: `Experience`, `TrainingExample`, `TrainingRun`. All fields are plain types (strings, ints, booleans) - no PyTorch or HuggingFace objects, so models can be imported without GPU dependencies.

#### `pipeline/generator.py` - Example Generator

`ExampleGenerator` takes one `Experience` and produces 5 `TrainingExample` objects - one per variant (direct, negative, scenario, comparative, reasoning). Each example is a `{"messages": [...]}` dict in TRL's conversational dataset format, ready for `SFTTrainer`.

#### `pipeline/curriculum.py` - Curriculum Manager

`CurriculumManager` assembles the final HuggingFace `Dataset` for a training run:

1. Load each `trained` experience's full set of training rows from the most recent run that trained it (`Database.get_cached_examples`; reuse, do not regenerate; validation probes excluded).
2. Generate new rows for `pending` experiences via `ExampleGenerator`.
3. Append the 19 static regularization examples from `groundcortex/static/regularization.json` (always fresh, never cached).
4. Generate a held-out validation probe for each experience in scope that does not have one yet. Probes are returned separately and never added to the `Dataset`.
5. Return the assembled `Dataset`, the training rows (stamped with the current run's id) and the new probes; the caller saves both to `training_examples`.

`build(run_id, train_ids=...)` with an explicit list of experience ids (from a scope strategy) keeps the same bookkeeping but puts only those experiences' examples (plus regularization) in the dataset - see [Training Scope and De-consolidation](#training-scope-and-de-consolidation).

#### `pipeline/scope.py` - Training Scope Strategies

`ScopeStrategy.select(db, run_id)` returns the experience ids a run trains on, or `None` for the default scope (all `pending` + `trained`). `SubsetScope(ids)` trains on a fixed list. `after_run()` is called once the run's adapter is registered. A strategy with `runs_without_pending = True` (the controller) is consulted even when nothing is pending; its `scope_unchanged()` then decides whether the run trains or is skipped.

#### `controller.py` - Consolidation Controller

Imported only when `GROUNDCORTEX_CONTROLLER__ENABLED=true`. Holds the chunk-identity reference document and fingerprint, the replica chunker, the feed client and fingerprint gate, usage attribution, the surprise probe, the routing / priority policy, the abstraction hook and `ControllerScope`, the scope strategy that `run_consolidation` passes to the run. See [Consolidation Controller](#consolidation-controller).

#### `identity.py` - Text Identity

`canonicalize()` and `chunk_uid()`: line-ending and Unicode normalization followed by SHA-256. Used for each experience's `chunk_uid` and by the controller.

#### `training/trainer.py` - LoRA Trainer

`LoRATrainer` wraps TRL's `SFTTrainer` with the configuration and patches validated by `examples/hypothesis.py`:

- Device detection: CUDA → MPS → CPU.
- `fp16=True` on CUDA only (MPS fp16 training raises errors in some PyTorch ops).
- `adamw_torch` on all devices (bitsandbytes is not a dependency).
- `dataloader_pin_memory=False` (MPS does not support pin_memory; suppresses a UserWarning).
- Adapter saved to `{output_dir}/v{n}_{timestamp}/` after training.

#### `consolidator.py` - Pipeline Orchestrator

`run_consolidation(trigger, db, config, inference_manager)` is the single function called by both the MCP tool and the cron scheduler. It:

1. Runs all ingestion adapters.
2. Checks `count_pending()` - returns `"skipped"` if zero (with the controller enabled, the run continues and the controller decides; see [Cycles](#what-a-controlled-run-does)).
3. Asks the scope strategy for the training scope: the default (all `pending` + `trained`), or the [Consolidation Controller](#consolidation-controller) when `GROUNDCORTEX_CONTROLLER__ENABLED=true`. This is the only point where the controller is plugged in; when it is disabled it is not imported.
4. Builds the training dataset via `CurriculumManager`, passing `inference_manager.generate_base` as the example generation function.
5. If `offload_during_training=true`: calls `inference_manager.offload()` to release the model from memory before training starts.
6. Trains via `LoRATrainer` (which loads its own copy of the base model).
7. If `offload_during_training=true`: calls `inference_manager.load_base()` to reload the model after training.
8. Marks all pending experiences as `trained`; saves the training run record.
9. Hot-swaps the new adapter in `InferenceManager`.
10. Returns a status dict.

If training raises an exception, the run is marked `"failed"`. If the model was offloaded, it is reloaded and the previously active adapter is restored.

#### `inference/manager.py` - Inference Manager

`InferenceManager` holds the base model in memory and manages PEFT multi-adapter hot-swap:

- `load_base()` - loads `AutoModelForCausalLM` and `AutoTokenizer` from the configured model name. Called once at startup and again after training when `offload_during_training=true`. Also clears the `is_training` flag.
- `load_adapter(adapter_path, version_id)` - calls `PeftModel.load_adapter()` to attach a LoRA adapter to the base model.
- `set_active(version_id)` - calls `model.set_adapter()` to activate a loaded adapter.
- `generate(messages, max_new_tokens)` - applies the chat template and runs `model.generate()` using the active adapter (or base model if no adapter is loaded).
- `generate_base(messages, max_new_tokens)` - same as `generate` but always uses the raw base model weights, bypassing any active LoRA adapter. Used during training example generation to prevent circular reinforcement.
- `answer_nll(question, answer)` - mean per-token negative log-likelihood of `answer` given `question` under the served model (one forward pass, no training). Used by the controller's [surprise probe](#surprise-probe); `MLXInferenceManager` implements it too.
- `offload()` - releases all model references from device memory and sets `is_training=True`. Called before `LoRATrainer` loads its own copy of the base model, keeping peak memory at 1× base model.
- `is_training` / `is_ready` properties - queried by the inference server and MCP server to return appropriate 503 responses.

Multiple adapters can be loaded simultaneously (`list_loaded_adapters()`). Switching between them with `set_active()` does not require reloading from disk.

`MLXInferenceManager` (macOS + `use_qlora=true`) has the same interface. Its `load_adapter()` also takes `stack_paths` for [Adapter Stacking](#adapter-stacking): the stacked adapters' low-rank updates are attached as frozen `FrozenLoRAStack` layers (`inference/mlx_stack.py`) underneath the adapter's own LoRA, whenever that adapter is active. `generate_base()` and `unload_adapter()` bypass them too. The MLX trainer uses the same layers to train a new adapter on top of its stack.

#### `inference_server.py` - FastAPI Inference Server

Module-level globals `_inference_manager` and `_config` are set by `init()` at startup. The two endpoints (`GET /v1/models`, `POST /v1/chat/completions`) use these globals. A middleware checks the bearer token against `config.inference_api_key` on every request when an API key is configured.

#### `mcp_server.py` - FastMCP MCP Server

`build_mcp_server(config, db, inference_manager)` creates a `FastMCP` instance and registers only the tools listed in `config.mcp_exposed_tools`. If the list is empty, all four tools are registered. Tool handlers are closures over `db` and `inference_manager` - no globals.

#### `scheduler.py` - APScheduler

`start_scheduler(consolidation_fn, config)` creates an `AsyncIOScheduler`, adds a job with `CronTrigger.from_crontab(config.cron_schedule)`, and starts it. Returns the scheduler instance (or `None` if `cron_enabled=False`). The scheduler runs in the same asyncio event loop as the uvicorn servers.

#### `__main__.py` - Entry Point

Starts all three services concurrently:

1. Loads base model and resumes the previously active adapter (if one exists in the DB).
2. Builds the MCP server and initializes the inference server.
3. Starts the APScheduler.
4. Runs both uvicorn servers with `asyncio.gather`.

Sets `PYTHONUTF8=1` before any imports via `os.environ.setdefault` - see [PYTHONUTF8](#pythonutf8) below.

### PYTHONUTF8

`PYTHONUTF8=1` is set unconditionally at process startup. TRL 1.4.0 reads `deepseekv3.jinja` without specifying `encoding=`, which raises `UnicodeDecodeError` on any system whose default locale is not UTF-8 (Windows cp1252, some minimal Linux containers). Setting `PYTHONUTF8=1` makes the default encoding UTF-8 everywhere, which is what TRL and every other modern library assumes.

For the test suite, set it in the shell before running pytest:

```powershell
# PowerShell
$env:PYTHONUTF8 = "1"; pytest
```

```bash
# bash
PYTHONUTF8=1 pytest
```

### Data Flow

```
Source file (local path or HTTP URL)
     │
     ▼ FileAdapter / RemoteFileAdapter
Compute SHA-256 → compare against source_files table
     │
     ├─ Hash unchanged → skip
     │
     └─ Hash changed or new
          │
          ├─ supersede old experiences for this source
          ├─ parse file into sections
          ├─ create pending Experience rows
          └─ update source_files (new hash + last_seen)
     │
     ▼ (consolidation triggered)
count_pending() == 0? → return "skipped"
     │
     ▼ CurriculumManager (uses InferenceManager.generate_base for example generation)
Load trained experiences → fetch each one's training rows from its latest run (no validation probes)
Load pending experiences → run ExampleGenerator → save new training_examples rows
Generate validation probes for experiences without one (held out, not trained on)
Append 19 regularization examples
Assemble HuggingFace Dataset
     │
     ▼ InferenceManager.offload()  [if OFFLOAD_DURING_TRAINING=true]
Release base model + adapters from device memory
is_training = True  →  inference/MCP endpoints return 503
     │
     ▼ LoRATrainer
Load base model weights (fresh copy)
Apply LoRA config (rank=32, all 7 projection layers)
SFTTrainer.train() with assistant_only_loss=True
Save adapter to {output_dir}/v{n}_{timestamp}/
Trainer model garbage collected
     │
     ▼ Database update
Mark pending experiences → trained (run_id = new run)
Create training_runs row (status=complete, is_active=1)
Clear is_active on previous run
     │
     ▼ InferenceManager.load_base()  [if OFFLOAD_DURING_TRAINING=true]
Reload base model + tokenizer
is_training = False
     │
     ▼ InferenceManager
load_adapter(adapter_path, version_id)
set_active(version_id)
     │
     ▼ Inference server
POST /v1/chat/completions now returns responses from new adapter
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| Configuration | Pydantic Settings + `.env` file |
| Database | SQLite via `sqlite3` stdlib |
| MCP server | FastMCP (streamable-http transport) |
| Inference server | FastAPI + uvicorn |
| Scheduler | APScheduler `AsyncIOScheduler` |
| HTTP client | `httpx` |
| LLM base model | Any HuggingFace causal LM; default `Qwen/Qwen3.5-2B` |
| LoRA training | PEFT + TRL `SFTTrainer` |
| Training data | HuggingFace `datasets` |
| Tensor ops | PyTorch (CUDA / MPS / CPU) |
| Packaging | `hatchling` build backend (`pyproject.toml`), installable via `uv` or `pip` |
| Tests | `pytest` - no GPU required |

---

## Configuration Reference

All settings use the `GROUNDCORTEX_` prefix. The config template is seeded to `~/.groundcortex/.env.example` on first run (pip install) or available at `groundcortex/config/.env.example` in the source tree (Docker / dev). It includes descriptions and defaults for every option.

**Root Directory**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_ROOT_DIR` | Base directory for all data, config, logs, and the pid file | `~/.groundcortex` |

**Model**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_MODEL_NAME` | HuggingFace model ID for the base model | `Qwen/Qwen3.5-2B` |
| `GROUNDCORTEX_OUTPUT_DIR` | Directory where trained LoRA adapters are saved | `$ROOT_DIR/adapters` |
| `GROUNDCORTEX_BUFFER_DB` | Path to the SQLite database file | `$ROOT_DIR/groundcortex.db` |

**Training Hyperparameters**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_RANK` | LoRA rank | `32` |
| `GROUNDCORTEX_ALPHA` | LoRA alpha (scaling factor) | `64` |
| `GROUNDCORTEX_LEARNING_RATE` | Learning rate | `5e-4` |
| `GROUNDCORTEX_EPOCHS` | Training epochs | `25` |
| `GROUNDCORTEX_BATCH_SIZE` | Per-device training batch size | `2` |
| `GROUNDCORTEX_GRADIENT_ACCUMULATION` | Gradient accumulation steps. Effective batch size = `batch_size × gradient_accumulation`. | `2` |
| `GROUNDCORTEX_OFFLOAD_DURING_TRAINING` | Release inference model from memory before training, keeping peak memory at 1× base model. When `false`, the trainer loads a second copy simultaneously - only viable with enough VRAM for two copies. Inference and MCP endpoints return 503 during training when this is `true`. | `true` |
| `GROUNDCORTEX_EVAL_ENABLED` | Run the quality gate after each training run. When `false`, all adapters are marked `complete` and hot-swapped regardless of quality. | `true` |
| `GROUNDCORTEX_EVAL_VALIDATION_THRESHOLD` | Minimum fraction (0.0–1.0) of held-out recall probes that must pass for the adapter to be accepted. | `0.6` |
| `GROUNDCORTEX_EVAL_SANITY_THRESHOLD` | Minimum normalised LLM-as-judge score (0.0–1.0) vs base model on general-knowledge questions. The raw 1–5 judge score is divided by 5 before comparison. | `0.6` |
| `GROUNDCORTEX_EVAL_MAX_PROBES` | Maximum number of held-out validation examples to evaluate (sampled from the full set). Caps evaluation time for large training sets. | `20` |
| `GROUNDCORTEX_JUDGE_MODE` | How recall probes are judged when the answer is not a verbatim or full content-word match. `strict`: the base model is asked only when the response contains at least half of the expected answer's significant words, and is asked whether the response states the expected answer. `lenient`: the base model is always asked whether the answers are similar - the behaviour of earlier releases, which may overstate recall. Any other value is rejected at startup. See [Quality gate](#quality-gate). | `strict` |
| `GROUNDCORTEX_USE_QLORA` | Enable 4-bit quantized LoRA. **CUDA**: uses torchao `Int4WeightOnlyConfig` (tinygemm kernels). **macOS / Apple Silicon**: auto-routes to mlx-lm when `use_qlora=true` and the `.[mlx]` extra is installed - see [macOS (Apple Silicon) - 4-bit QLoRA](#macos-apple-silicon--4-bit-qlora). **CPU / MPS without mlx-lm**: fp16 fallback (no quantization, gradient checkpointing still enabled). | `false` |
| `GROUNDCORTEX_ADAPTER_STACK_DEPTH` | Number of previous adapters each new adapter is trained (and served) on top of, frozen. `0` = train and serve over the base model only. An adapter can only be loaded while this equals the depth it was trained with. MLX backend only. See [Adapter Stacking](#adapter-stacking). | `0` |
| `GROUNDCORTEX_STACK_ANCHOR_WEIGHT` | Experimental. Weight `w` of a KL penalty that keeps a stacked adapter from changing the frozen stack's answers on unchanged facts outside the current training scope (matched by `chunk_uid`; edited or deleted facts are not anchored). `0` = off. Needs `GROUNDCORTEX_ADAPTER_STACK_DEPTH >= 1`; ignored at depth 0. MLX backend only. See [Stack anchoring](#stack-anchoring). | `0` |
| `GROUNDCORTEX_STACK_REHEARSE_STANDALONE` | Experimental. `true` trains the examples of in-scope facts that the frozen stack already holds (matched by `chunk_uid`) with the frozen stack switched off, so the new adapter learns to answer them by itself. Other examples train with the stack on. Needs `GROUNDCORTEX_ADAPTER_STACK_DEPTH >= 1`; ignored at depth 0. MLX backend only. See [Standalone rehearsal](#standalone-rehearsal). | `false` |
| `GROUNDCORTEX_NUM_LORA_LAYERS` | Number of top model layers to apply LoRA to. `0` = all layers. Limiting this has two effects: (1) **OOM prevention** - large MoE models create `O(n_experts × rank)` trainable parameters per layer; Adam's optimizer state can exceed available device memory when all layers are targeted; (2) **overfitting prevention** - with small training datasets, fewer trainable parameters prevents the model from fully memorizing training examples, which preserves general capabilities. | `0` |

**Ingestion Sources**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_SOURCE_PATHS` | Comma-separated local file paths to ingest | *(empty)* |
| `GROUNDCORTEX_REMOTE_SOURCE_URLS` | Comma-separated HTTP URLs serving file content | *(empty)* |
| `GROUNDCORTEX_REMOTE_SOURCE_API_KEY` | Bearer token sent to all remote source URLs | *(empty)* |

**Ingestion - Sectioning**

Controls how source file content is split into experiences. The splitter runs three stages in sequence: heading → paragraph → word. Each stage is independently configurable.

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_SECTION_DEPTH` | Max heading level to split on. `1` = `#` only, `2` = `#`+`##`, `3` = `#`+`##`+`###` | `3` |
| `GROUNDCORTEX_PARAGRAPH_SPLIT_ENABLED` | Further split heading sections on paragraph boundaries | `true` |
| `GROUNDCORTEX_PARAGRAPH_SPLITTER` | String used to detect paragraph boundaries. Use `\n\n` for blank-line paragraphs, `\n` for single newlines. | `\n\n` |
| `GROUNDCORTEX_PARAGRAPH_MIN_CHARS` | Discard paragraphs shorter than this many characters. `0` = keep all | `25` |
| `GROUNDCORTEX_WORD_SPLIT_ENABLED` | Further split long paragraphs by word count | `true` |
| `GROUNDCORTEX_WORD_SPLIT_SIZE` | Maximum words per chunk | `50` |
| `GROUNDCORTEX_WORD_SPLIT_OVERLAP` | Overlapping words between adjacent word-split chunks (preserves context at boundaries) | `5` |

**Cron Scheduler**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_CRON_ENABLED` | Enable/disable the automatic cron scheduler | `true` |
| `GROUNDCORTEX_CRON_SCHEDULE` | Cron expression for the consolidation schedule | `0 2 * * *` |

**MCP Server**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_MCP_HOST` | Host address the MCP server binds to | `127.0.0.1` |
| `GROUNDCORTEX_MCP_PORT` | TCP port the MCP server listens on | `4343` |
| `GROUNDCORTEX_MCP_API_KEY` | Bearer token required on every MCP request. When unset, no authentication is enforced. | *(empty)* |
| `GROUNDCORTEX_MCP_EXPOSED_TOOLS` | Comma-separated list of tools to expose. Empty = all four tools. Valid values: `trigger_consolidation`, `get_status`, `list_adapters`, `switch_adapter` | *(empty - all exposed)* |

**Inference Server**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_INFERENCE_HOST` | Host address the inference server binds to | `127.0.0.1` |
| `GROUNDCORTEX_INFERENCE_PORT` | TCP port the inference server listens on | `4344` |
| `GROUNDCORTEX_INFERENCE_API_KEY` | Bearer token required on every inference request. When unset, no authentication is enforced. | *(empty)* |

**Debugging**

| Variable | Description | Default |
|---|---|---|
| `GROUNDCORTEX_LOG_REQUESTS` | When `true`, appends all inference requests and responses to `data/inference.log`, and all MCP tool calls and results to `data/mcp.log`. Each entry is one JSON line prefixed with a timestamp. Useful for debugging what clients are sending. | `false` |

**Consolidation Controller**

The `GROUNDCORTEX_CONTROLLER__*` group (double underscore) configures the controller. It is off by default and every other setting in the group is inert until `GROUNDCORTEX_CONTROLLER__ENABLED=true`.

| Variable | Default |
|---|---|
| `GROUNDCORTEX_CONTROLLER__ENABLED` | `false` |
| `GROUNDCORTEX_CONTROLLER__FEED_BASE_URL` | *(empty)* |
| `GROUNDCORTEX_CONTROLLER__FEED_TOKEN` | *(empty)* |
| `GROUNDCORTEX_CONTROLLER__FEED_WORKSPACE` | `default` |
| `GROUNDCORTEX_CONTROLLER__FEED_TIMEOUT` | `10` |
| `GROUNDCORTEX_CONTROLLER__FEED_MAX_AGE` | `86400` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_TOKENS` | `400` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_OVERLAP` | `80` |
| `GROUNDCORTEX_CONTROLLER__CHUNK_TOKENIZER` | `len4` |
| `GROUNDCORTEX_CONTROLLER__ALPHA_SURPRISE` | `1.0` |
| `GROUNDCORTEX_CONTROLLER__BETA_IMPORTANCE` | `1.0` |
| `GROUNDCORTEX_CONTROLLER__GAMMA_FORGETTING` | `1.0` |
| `GROUNDCORTEX_CONTROLLER__BUDGET_K` | `50` |
| `GROUNDCORTEX_CONTROLLER__MATURATION_CYCLES` | `1` |
| `GROUNDCORTEX_CONTROLLER__VOLATILITY_WINDOW` | `3` |
| `GROUNDCORTEX_CONTROLLER__VOLATILITY_MIN_EDITS` | `2` |
| `GROUNDCORTEX_CONTROLLER__MIN_ACCESS_COUNT` | `2` |
| `GROUNDCORTEX_CONTROLLER__SR_INITIAL_INTERVAL` | `1.0` |
| `GROUNDCORTEX_CONTROLLER__SR_EASE` | `2.5` |
| `GROUNDCORTEX_CONTROLLER__SR_MAX_INTERVAL` | `30.0` |

Descriptions are in [Enabling the Controller](#enabling-the-controller).

**Configuration priority (highest wins):**

```
environment variables  >  .env file  >  built-in defaults
```

---

## CLI Commands

GroundCortex ships a CLI for starting the server and managing adapters without an MCP client.

### `--start` / `--stop`

```bash
groundcortex           # start as background daemon (same as --start)
groundcortex --start   # start daemon, stopping any running instance first
groundcortex --stop    # stop the running daemon
```

`--start` (and the bare `groundcortex` command) spawns the server as a background process, writes
a PID file to `$ROOT_DIR/groundcortex.pid`, and appends logs to `$ROOT_DIR/groundcortex.log`. The
terminal is free immediately after the command returns.

`--start` always stops any running instance first, so it doubles as a restart command - safe to
run after a config change.

```
GroundCortex started (PID 12345).
Logs : ~/.groundcortex/groundcortex.log
Stop : groundcortex --stop
```

`--stop` sends SIGTERM, waits up to 5 seconds for a clean shutdown, then SIGKILL if needed.

### `--status`

```bash
groundcortex --status
```

Shows server state, the current base model, active adapter version, total adapter count
(compatible with the current base model only), and last training timestamp. Reads the local
database - no server required, though server state is shown when the daemon is running.

Example output:
```
Server         : running (PID 12345)
Base model     : mlx-community/Qwen3.6-35B-A3B-4bit
Active adapter : v2
Total adapters : 2
Last trained   : v2 at 2026-05-17T09:00:00
```

### `--list`

```bash
groundcortex --list
```

Prints all non-deleted trained adapters in chronological order (oldest first). Shows adapters
from all base models, not just the current one. Reads the local database directly - no server
required.

Example output:
```
 INDEX  VERSION     STATUS      COMPAT  ACTIVE  MODEL                                CREATED
    -2  v1          complete    ok              mlx-community/Qwen3.6-35B-A3B-4bit  2026-05-15T10:00:00
    -1  v2          complete    ok      yes     mlx-community/Qwen3.6-35B-A3B-4bit  2026-05-17T09:00:00
```

The `COMPAT` column shows `ok` when the adapter's base model matches `GROUNDCORTEX_MODEL_NAME`,
or `!` when it was trained on a different model and cannot be loaded.

### `--switch VERSION`

```bash
groundcortex --switch v2          # by version name
groundcortex --switch -1          # most recently trained adapter
groundcortex --switch -2          # second-to-last adapter
groundcortex --switch base        # unload LoRA, revert to base model
groundcortex --switch -1 --force  # force-load latest, even if no-pass
groundcortex --switch v2 -f       # short form of --force
```

Sends a request to the running inference server to switch adapters. **Requires the server to be
running.** Exits with an error and a clear message if the server is not reachable.

Negative indices count backwards from the most recently trained non-deleted adapter: `-1` is the
latest, `-2` is one before that, etc. Without `--force`, only `complete` adapters are counted.
With `--force`, `no-pass` adapters are also included in the index range.

If the target adapter has `status=no-pass`, the command prints an error with its recall and
sanity scores and exits. Use `--force` / `-f` to bypass the quality gate and load it anyway.

`"base"` unloads LoRA entirely so the next generation request uses the raw base model weights.
This does not reload the model - adapters remain loaded in memory and can be re-enabled with any
subsequent `--switch <version>` call, which serves that adapter exactly as before (its weights and
its LoRA scale from `adapter_config.json`). The same `"base"` value is also accepted by the MCP
`switch_adapter` tool.

Auth: if `GROUNDCORTEX_INFERENCE_API_KEY` is set, the CLI reads it from `.env` and passes it
automatically.

### `--delete VERSION`

```bash
groundcortex --delete v1
groundcortex --delete -3
```

Soft-deletes an adapter: marks it `status = deleted` in the database and removes the adapter
files from disk. The database row is kept so version numbering history is preserved. No server
required.

**Refuses to delete the currently active adapter.** Switch to another adapter or `base` first:

```bash
groundcortex --switch base
groundcortex --delete v1
```

**Refuses to delete an adapter that another adapter is stacked on** (see
[Adapter Stacking](#adapter-stacking)). The error lists the adapters that depend on it; delete
those first:

```
Error: Adapter v2 is part of the adapter stack of: v3. Delete those adapters first.
```

Deleted adapters are excluded from negative index resolution, so `-1` always refers to the latest
non-deleted, complete adapter.

### `--train`

```bash
groundcortex --train
```

Triggers the consolidation pipeline on the running daemon: ingests any new buffer entries,
generates training examples, fine-tunes a new LoRA adapter, and runs the quality gate. Equivalent
to calling the `trigger_consolidation` MCP tool or waiting for the cron scheduler to fire.

The command returns immediately after the daemon acknowledges the request. Training runs in the
background inside the daemon process; monitor progress via logs or `--status`:

```
Training started.
Monitor: groundcortex --status
Logs   : ~/.groundcortex/groundcortex.log
```

If training is already in progress, the command prints an error and exits non-zero. Requires the
server to be running.

### `--dry-run`

```bash
groundcortex --dry-run
```

Previews what would be trained without running the training pipeline. The daemon reads all
configured source files, splits them into chunks using the current sectioning config, and generates
Q&A examples for each chunk using the loaded model - exactly as a real consolidation would, but
without writing to the database or training.

Results are written to `$ROOT_DIR/dry-run.md` (default: `~/.groundcortex/dry-run.md`). Each chunk
appears as a Markdown section with the raw content blockquoted and the generated Q&A pairs in a
fenced JSON code block:

```markdown
## Chunk 1 of 5
**Source:** `file:/path/to/notes.md`

**Content:**

> # Section Title
> The actual chunk text here...

**Generated Q&A:**

\`\`\`json
[
  { "question": "...", "answer": "...", "variant": "generated" },
  ...
]
\`\`\`
```

Use this command to verify that your source files are sectioned correctly and that the generated
Q&A is high quality before committing to a full training run.

Requires the daemon to be running. Returns immediately after writing the file.
