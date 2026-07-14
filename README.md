# MIRA

This repository contains the anonymous reference implementation of **MIRA:
Mid-training Rubric Anchoring for Source-Aware Data Selection**.

MIRA separates rubric discovery from scalable scoring:

1. cluster heterogeneous sources by their mean content embeddings;
2. ask a frontier judge to produce free-form quality judgments;
3. cluster judgment points into group-specific anchor rubrics;
4. obtain anchored teacher labels and distill one scorer per group;
5. estimate source-by-dimension reliability on held-out labels;
6. aggregate scores with a post-hoc reliability mask;
7. select records at global, group, or source granularity.

The repository contains code and prompts only. Model weights and training
corpora are distributed separately.

## Installation

```bash
python -m pip install -e .
```

To compute embeddings locally:

```bash
python -m pip install -e ".[embedding]"
```

## Expected data formats

Records are JSON objects with at least:

```json
{
  "id": "record-id",
  "source": "source-name",
  "group": "optional-group-id",
  "format": "text",
  "content": "training record",
  "num_tokens": 128
}
```

For QA, provide `query`, `response`, and optionally `think`. For agent
records, provide `messages` and optionally `tools`.

Teacher and student score files use:

```json
{
  "id": "record-id",
  "source": "source-name",
  "group": "group-id",
  "dims": {
    "A1": {"name": "Correctness", "score": 7, "reason": "..."}
  },
  "overall": 7.0
}
```

## Pipeline

### 1. Source grouping

Compute record embeddings and group sources by their normalized mean vectors:

```bash
python scripts/embed_inputs.py \
  --input records.jsonl \
  --mode source \
  --output outputs/source_embeddings.npz

python scripts/build_source_groups.py \
  --embeddings outputs/source_embeddings.npz \
  --groups 5 \
  --output outputs/source_groups.json

python scripts/assign_source_groups.py \
  --input records.jsonl \
  --assignments outputs/source_groups.json \
  --output outputs/grouped_records.jsonl
```

### 2. Rubric discovery

Run free-dimension teacher scoring, then embed each
`"<dimension name>: <reason>"` judgment point. The two scripts share the same
deterministic flattening function, so the vectors remain aligned:

```bash
python scripts/score_records.py \
  --input outputs/grouped_records.jsonl \
  --output outputs/free_dim_scores.jsonl \
  --mode free \
  --api-base https://example.com/v1 \
  --model judge-model

python scripts/embed_inputs.py \
  --input outputs/free_dim_scores.jsonl \
  --mode judgment \
  --output outputs/judgment_embeddings.npy

python scripts/build_rubrics.py \
  --judgments outputs/free_dim_scores.jsonl \
  --embeddings outputs/judgment_embeddings.npy \
  --anchors-per-group 15 \
  --output outputs/anchors.jsonl
```

### 3. Teacher scoring

```bash
export OPENAI_API_KEY=...
python scripts/score_records.py \
  --input records.jsonl \
  --output outputs/teacher_scores.jsonl \
  --mode anchored \
  --anchors outputs/anchors.jsonl \
  --api-base https://example.com/v1 \
  --model judge-model
```

The client accepts any OpenAI-compatible chat completion endpoint. No service
address or credential is hard-coded.

### 4. Distillation data

```bash
python scripts/build_distillation_data.py \
  --records records.jsonl \
  --scores outputs/teacher_scores.jsonl \
  --anchors outputs/anchors.jsonl \
  --output outputs/distillation.jsonl
```

The output is ShareGPT-style supervised data. Train one scorer per group with
your preferred full-parameter or parameter-efficient SFT framework.

### 5. Reliability mask

```bash
python scripts/build_reliability_mask.py \
  --teacher heldout_teacher.jsonl \
  --student heldout_student.jsonl \
  --output outputs/reliability_mask.json \
  --max-mae 1.0
```

### 6. Source-aware selection

```bash
python scripts/select_records.py \
  --input student_scores.jsonl \
  --mask outputs/reliability_mask.json \
  --granularity group \
  --token-budget 25000000000 \
  --output outputs/selected.jsonl
```

Supported granularities are `global`, `group`, and `source`. Group and
source budgets are allocated in proportion to the input token mixture unless
explicit budgets are supplied.

## Prompts

The complete free-dimension and anchored-scoring templates are defined in
[`src/mira/prompts.py`](src/mira/prompts.py). They use the same 0--10
training-utility bands and `[A1] ... [A15]` output schema as the paper.

## Privacy and portability

This release intentionally excludes internal endpoints, cluster submission
scripts, absolute paths, credentials, logs, raw corpora, and model weights.
All runtime-specific values are supplied through CLI arguments or environment
variables.
