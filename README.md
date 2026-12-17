# Docling Japanese Books

[![Python CI](https://github.com/paazmaya/docling-japanese-books/actions/workflows/ci.yml/badge.svg)](https://github.com/paazmaya/docling-japanese-books/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/paazmaya/docling-japanese-books/graph/badge.svg)](https://codecov.io/gh/paazmaya/docling-japanese-books)

Japanese document conversion and semantic search powered by
[IBM Granite Docling v2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b),
[Docling](https://github.com/docling-project/docling), and
[Qdrant](https://qdrant.tech/).

![Duckling in hakama reading a Japanese book](./logo.png)

## What it does

- Converts PDFs, office documents, web documents, and images with Docling.
- Uses Granite Docling v2 2B for PDF/image OCR, reading order, headings, lists,
  tables, formulas, picture text, captions, and picture descriptions.
- Exports lossless JSON, Markdown, HTML, and chunked JSONL.
- Keeps hash-named extracted images and image manifests.
- Chunks structured Docling documents for semantic search.
- Supports BGE-M3, Jina v4, Snowflake Arctic, and MiniLM embedding evaluation.
- Stores production embeddings in persistent local Qdrant or a remote Qdrant
  deployment.

Granite Docling is the only document-understanding model in the conversion path.
The older 258M tokenizer, separate OCR engines, and separate Granite Vision
picture model are no longer used.

## Key features

- Specialized Japanese PDF and scanned-page handling through Granite Docling
  v2 2B.
- Structure-preserving OCR for headings, reading order, lists, tables, formulas,
  code, and pictures.
- SHA-256 image filenames for content-based deduplication plus per-document
  manifests and captions/descriptions.
- Optional Unlimited-SVG sidecars for editable drawings, diagrams, and charts,
  while retaining the original PNG as the canonical fallback.
- Batch processing with Rich progress and explicit success/partial/failure
  counts.
- Four embedding models and four chunking strategies for local evaluation.
- Image-aware chunk metadata, document filtering, vector similarity scores, and
  replace-on-reprocess storage.
- Local-first model, output, image, and vector storage so generated assets stay
  inside the project.
- `uv`, Ruff, pytest, type-oriented Python code, and pinned/reproducible
  dependency resolution.

## Architecture

```mermaid
flowchart LR
    A[Japanese documents] --> B[Docling VlmPipeline]
    B --> C[Granite Docling v2 2B]
    C --> D[DoclingDocument]
    D --> E[JSON / Markdown / HTML]
    D --> F[Images and manifests]
    F -->|opt-in isolated worker| GSVG[PNG + editable SVG]
    D --> G[Docling hierarchical chunks]
    G --> H[Embedding model]
    H --> I[(Qdrant)]
    J[Query] --> H
    H --> I
    I --> K[Ranked chunks]
```

## Requirements

- Python 3.12 or newer
- `uv`
- About 6 GB of model storage for Granite Docling v2 2B in bfloat16, plus
  storage for the selected embedding model
- Apple Silicon, CUDA, or CPU capacity supported by Docling's VLM engines
- Optional SVG generation: x86-64 Linux with an NVIDIA BF16-capable GPU and
  Python 3.12 worker environment

The default backend is Docling `AUTO_INLINE`. On Apple Silicon, supported
models use MLX when available; otherwise Docling selects Transformers. The
accelerator remains `auto` instead of forcing CUDA.

## Installation

```bash
git clone https://github.com/paazmaya/docling-japanese-books.git
cd docling-japanese-books
uv sync
```

The dependency set uses the official modular `docling-slim` distribution with
only the required PDF, office/web, VLM, and chunking extras.

Pre-download the production conversion and embedding models:

```bash
uv run docling-japanese-books download
```

Models are cached below `.models/`. Use `--force` to refresh them.

Unlimited-SVG is not part of the main dependency environment because it
requires isolated Torch and Transformers versions. To enable the optional
SVG path, prepare its worker environment separately:

```bash
uv sync --project workers/unlimited_svg --python 3.12
```

Remote SVG execution is disabled by default. Before using the default Hugging
Face model, configure `svg.model_revision` with a reviewed full 40-character
commit hash and explicitly set `svg.trust_remote_code` to `true`, or point
`svg.model` at a reviewed local model directory.

### Model inventory

| Role | Model | Dimension / size | Notes |
| --- | --- | --- | --- |
| Document conversion | [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) | about 6 GB bfloat16 storage | DocLang, layout, OCR, tables, formulas, picture text and descriptions |
| Default embedding | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 1,024 | Production default and late-chunking path |
| Evaluation embedding | [`jinaai/jina-embeddings-v4`](https://huggingface.co/jinaai/jina-embeddings-v4) | 2,048 | Quantization-aware and task-aware |
| Evaluation embedding | [`Snowflake/snowflake-arctic-embed-l-v2.0`](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) | 1,024 | Traditional chunking comparison |
| Baseline embedding | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384 | Lightweight traditional baseline |

The conversion and active embedding models are placed in Docling/Hugging Face
compatible locations under `.models/`. Evaluation-only models are loaded on
demand by the evaluation workflows.

## Quick start

Process all supported documents below a directory:

```bash
uv run docling-japanese-books process test_docs/
```

Generate editable SVG sidecars for extracted pictures with the isolated
Unlimited-SVG worker:

```bash
uv run docling-japanese-books process test_docs/ --svg
```

This is disabled by default and currently requires x86-64 Linux with a
BF16-capable NVIDIA GPU. A missing worker, GPU, timeout, or invalid model output
does not delete the PNG or fail the containing document.

Preview discovery without conversion:

```bash
uv run docling-japanese-books process test_docs/ --dry-run
```

Search the local index:

```bash
uv run docling-japanese-books search "空手道" --limit 5
```

Show local or remote database configuration:

```bash
uv run docling-japanese-books config-db
uv run docling-japanese-books config-db --mode remote \
  --remote-url https://your-cluster.qdrant.io \
  --api-key your-key --test-connection
```

Command overview:

```bash
# Prefetch or refresh model artifacts.
uv run docling-japanese-books download [--force] [--verbose]

# Discover and process recursively.
uv run docling-japanese-books process DIRECTORY [--dry-run] [--verbose]

# Semantic search and evaluation.
uv run docling-japanese-books search "martial arts" [--limit 5] [--verbose]
uv run docling-japanese-books evaluate [--documents INPUT.json] [--output RESULTS.json]

# Inspect the configured strategy and all-model analysis.
uv run docling-japanese-books chunking capabilities [--model MODEL]
uv run docling-japanese-books chunking analyze
```

## Output

```text
output/
├── raw/
│   └── document.json
├── processed/
│   ├── document.md
│   └── document.html
├── chunks/
│   └── document_chunks.jsonl
└── images/
    └── document/
        ├── <sha256>.png
        ├── <sha256>.svg  # present only after successful --svg conversion
        └── document_manifest.json
```

JSONL records are valid UTF-8 JSON with one object per line.

Generated evaluation artifacts can also appear at the repository root:

```text
embedding_evaluation_results.json
embedding_evaluation_snowflake_results.json
embedding_evaluation_snowflake.log
chunking_analysis.json
chunking_report.md
```

## Document conversion

PDFs and images use `VlmPipeline` with the
`granite_docling_v2_2b` preset:

- prompt: `<doclang> [<detailed>]`
- output: DocLang, deserialized to `DoclingDocument`
- engine: `AUTO_INLINE`
- page scale: 2x
- native picture and page retention

This single pass replaces separate OCR, table extraction, and picture-caption
models. Other configured office/web formats continue to use Docling's format
backends.

### Optional SVG reconstruction

With `--svg`, each Docling picture is passed to a long-lived
[`baidu/Unlimited-SVG`](https://github.com/baidu/Unlimited-SVG) worker. The
worker uses the upstream 2048 x 2048 global-view preprocessing path and is
kept in a separate `uv` environment so its model stack cannot conflict with
Granite Docling.

Successful output is validated as XML, restricted to safe SVG constructs, and
saved as a content-addressed sidecar beside the original PNG. The image manifest,
Markdown/HTML extracted-image section, and chunk/image metadata identify the SVG
when available.

PNG remains canonical. Unlimited-SVG is a generative redrawer rather than a
lossless extractor, so generated SVGs can change small text, Japanese glyphs,
axis labels, line geometry, or fine details. Review important charts and
drawings before treating the SVG as authoritative. Apple Silicon/MLX and CPU
inference require a separate backend and are not enabled by this integration.

## Qdrant

### Embedded local mode

Local mode requires no Docker services:

```bash
export QDRANT_DEPLOYMENT_MODE=local
uv run docling-japanese-books process test_docs/
```

Data is stored in `.database/qdrant/`. Qdrant is implemented in Rust and used
through the Python `qdrant-client`.

### Remote or Qdrant Cloud

```bash
export QDRANT_DEPLOYMENT_MODE=remote
export QDRANT_URL=https://your-cluster.qdrant.io
export QDRANT_API_KEY=your-key
uv run docling-japanese-books config-db --test-connection
```

The collection defaults to BGE-M3's 1,024-dimensional vectors. Switching to an
embedding model with another dimension must use a new collection or rebuild the
index; the application fails before insertion instead of writing incompatible
vectors.

### Migrating from older versions

Milvus/Zilliz storage is not read in place. To migrate, install the upgraded
version, configure Qdrant, and reprocess the source directory. Reprocessing
replaces any existing Qdrant chunks with the same document ID.

## Chunking and embedding evaluation

Production indexing keeps native Docling hierarchical chunks for export and
uses the configured late-chunking path for BGE-M3. Evaluation commands retain
traditional, late, hybrid, and hierarchical comparisons across:

- `BAAI/bge-m3`
- `jinaai/jina-embeddings-v4`
- `Snowflake/snowflake-arctic-embed-l-v2.0`
- `sentence-transformers/all-MiniLM-L6-v2`

```bash
uv run docling-japanese-books evaluate
uv run docling-japanese-books chunking analyze
uv run docling-japanese-books chunking capabilities
```

Research scripts remain in `scripts/`, but benchmarking models are not loaded
for normal conversion and search.

### Strategy behavior

- **Late**: tokenize/embed the full document, then average-pool token spans for
  each chunk. This preserves cross-sentence and cross-chunk context but costs
  more memory and processing time.
- **Traditional**: split first, then embed each chunk independently. This is
  fast, universal, and the useful baseline.
- **Hybrid**: select a model-preferred strategy and fall back to traditional
  chunking if token-level access or model-specific features are unavailable.
- **Hierarchical**: generate several chunk granularities for evaluation or
  retrieval studies.

Japanese chunking respects the sentence endings `。！？`, mixed Western
punctuation, quotes, honorifics, and mixed kanji/hiragana/katakana script.
Defaults are 512 tokens with a 50-token overlap; late chunking currently uses
up to 800 tokens, while hierarchical evaluation can use 200/400/800-token
views.

The checked-in evaluation reports contain historical Japanese-document
measurements. Treat them as snapshots rather than model-independent guarantees:
rerun evaluation after changing the VLM, embedding model, prompt, documents, or
dependency versions. The evaluation workflows produce raw metrics so results
can be compared instead of relying only on percentages in documentation.

See [CHUNKING_STRATEGIES_COMPLETE_GUIDE.md](./CHUNKING_STRATEGIES_COMPLETE_GUIDE.md)
for the detailed strategy, migration, and troubleshooting reference.

## Configuration

The defaults live in
[`src/docling_japanese_books/config.py`](./src/docling_japanese_books/config.py).

Important settings include:

| Setting | Default |
| --- | --- |
| Conversion model | `ibm-granite/granite-docling-v2-2b` |
| VLM preset | `granite_docling_v2_2b` |
| VLM tasks | `detailed` |
| Rendering scale | `2.0` |
| Embedding model | `BAAI/bge-m3` |
| Qdrant mode | `local` |
| Local Qdrant path | `.database/qdrant` |
| Maximum file size | 100 MB |
| Maximum pages | 1,000 |
| Default chunk size | 512 tokens |
| Late chunk size | 800 tokens |
| Chunk overlap | 50 tokens |
| Minimum chunk length | 20 tokens |
| Processing batch | 10 documents |
| Output | JSON, Markdown, HTML, JSONL |

Supported extensions are PDF, DOCX, PPTX, HTML/HTM, Markdown, text, PNG, JPG,
and JPEG. The Granite VLM pipeline is used for PDF/image inputs; office and web
documents retain Docling's native format backends. Page and picture images are
enabled at 2x scale.

### Qdrant payload

Each point stores:

- the chunk text and ordinal chunk index;
- the source document ID, file path, file size, and processing timestamp;
- the embedding model and chunking method;
- image-presence state and up to five image hashes.

Search uses cosine similarity. An optional document filter restricts matches
to one document ID. Reprocessing a document deletes that document's previous
points before insertion, preventing duplicate indexes.

## Vector quantization reference

`scripts/quantization_analysis.py` estimates storage for 1,024-dimensional
BGE-M3 vectors. Run it after changing the book count, page count, chunk size,
or overlap assumptions:

```bash
uv run python scripts/quantization_analysis.py
```

Historical estimates for 100 books, 80 pages per book, are summarized below.
These are capacity-planning estimates and include the script's assumptions;
they are not benchmark guarantees for every Qdrant deployment.

| Method | Relative storage | Compression | Estimated accuracy loss | Complexity | Typical use |
| --- | ---: | ---: | ---: | --- | --- |
| BFloat16 | 50% | 50% | 1.5% | Simple | ML-oriented production |
| Float16 | 50% | 50% | 1% | Simple | General production |
| INT8 / SQ8 | 25% | 75% | 5–6% | Moderate | Cost optimization |
| INT4 | 12.5% | 87.5% | 12% | Moderate | High-throughput retrieval |
| Binary | 3.125% | 96.875% | 25% | Moderate | Extreme compression |
| Float32 | 100% | baseline | 0% | Simple | Accuracy baseline |

The production path currently stores full-precision vectors. Apply a Qdrant
quantization configuration only after evaluating the loss on representative
Japanese queries; dense kanji/hiragana/katakana text can expose quality loss
that storage-only estimates do not show.

## Development

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest
```

The real Granite model smoke test is intentionally opt-in because its weights
are several gigabytes. Unit tests verify preset construction, exports, CLI
behavior, embedding logic, and local Qdrant CRUD/search without model downloads.

Useful development commands:

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest
uv build
```

Run the real one-page conversion smoke test after downloading the Granite model:

```bash
DOCLING_RUN_MODEL_SMOKE=1 \
  uv run pytest tests/test_granite_pipeline.py::test_real_granite_conversion_one_page -s
```

The smoke test extracts one page from a repository fixture before conversion,
so it validates the VLM without processing an entire historical book.

## Troubleshooting

### Model not found in `artifacts_path`

Run `uv run docling-japanese-books download --force`. The 2B checkpoint must
be stored in `.models/ibm-granite--granite-docling-v2-2b`, including completed
`.safetensors` files; a directory containing only metadata or partial download
files is intentionally treated as incomplete.

### Dimension mismatch

The configured collection uses 1,024 dimensions for BGE-M3. Switching to Jina
v4 (2,048) or MiniLM (384) requires a new Qdrant collection or rebuilding the
index. The application fails before upsert rather than silently combining
incompatible vectors.

### Dry-run should not load models

`process --dry-run` initializes only file discovery. If a model is loaded during
dry-run, check that the normal `process` command path is being invoked without
the flag.

### Late chunking runs out of memory

Use the traditional or hybrid strategy for evaluation, process smaller
documents, or reduce the configured chunk size. Late chunking embeds the full
document before pooling and is intentionally more memory intensive.

## Test documents

The repository includes authentic Japanese documents for testing and
evaluation.

### 奥技秘術 空手道 (Okugi Hijutsu Karate-do)

- **Author**: 富名腰 義珍 (Toyama Kanken)
- **Publisher**: 田中書店 (Tanaka Shoten), Tokyo, 1956
- **Scope**: 13.2 MB, 125 pages
- **Subject**: Karate techniques and secret methods
- **Source**: [University of Hawaii Digital Collections](https://evols.library.manoa.hawaii.edu/items/30a4db26-f24a-40fd-9128-1bd84393b902)
- **File**: `test_docs/toyoma-okugi1956.pdf`

### 広島県武術家伝 (Hiroshima-ken Bujutsu-ka Den)

- **Author**: 手島益雄 (Tejima Masuo)
- **Publisher**: 東京芸備社 (Tokyo Geibi-sha), 1925
- **Scope**: 4.7 MB
- **Subject**: Biographies of martial artists in Hiroshima Prefecture
- **Source**: [National Diet Library Digital Collections](https://dl.ndl.go.jp/pid/1939799/1/5)
- **File**: `test_docs/広島県武術家伝_1939799_0001.pdf`

### 薙刀体操法 (Naginata Taiso-ho)

- **Author**: 小沢卯之助 (Ozawa Unosuke)
- **Publisher**: 宝文館 (Hobunkan), 1903
- **Scope**: 36.0 MB, 104 pages
- **Subject**: Naginata exercise methods
- **Source**: [National Diet Library Digital Collections](https://dl.ndl.go.jp/en/pid/860420)
- **File**: `test_docs/薙刀体操法_860420_0001.pdf`

### 集住と余暇より生まれるコミュニティ活動からみた生活空間計画に関する研究

- **Author**: 川岸梅和 (Kawagishi Umekazu)
- **Scope**: 47.8 MB, academic thesis
- **Subject**: Community planning and residential life research
- **Source**: [National Diet Library Digital Collections](https://dl.ndl.go.jp/en/pid/3143445)
- **File**: `test_docs/集住と余暇より生まれるコミュニティ活動からみた生活空間計画に関する研究_3143445_0001.pdf`

Consult the linked collection records for usage terms before redistributing
source documents or generated derivatives.

## Future work

- Streaming/region-aware processing for very large PDF files.
- Incremental processing that records source hashes and skips unchanged
  documents.
- More Qdrant payload indexes for Japanese metadata and image filters.
- Reproducible benchmark fixtures for historical conversion/evaluation reports.

## License

MIT. Model and library licenses remain governed by their upstream projects:

- [Docling](https://github.com/docling-project/docling)
- [Granite Docling v2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b)
- [Qdrant](https://github.com/qdrant/qdrant)
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers)
- [BGE-M3](https://huggingface.co/BAAI/bge-m3)
- [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4)
- [Snowflake Arctic Embed L v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
