# ADR 0001: Grade with an LLM before answering

## Status

Accepted.

## Context

Vector similarity always returns *something*: the nearest neighbours of a
query embedding, however far away they actually are. On a corpus that has
drifted (renamed pages, deleted sections, stale chunks still indexed) the top
hit can be topically adjacent but useless, and a generator that trusts it will
happily produce a fluent, wrong answer. Pure score thresholds do not fix this
either: cosine scores are not calibrated across queries or embedding models, so
a single cut-off is either too permissive or refuses good answers.

## Decision

Insert an explicit grading node between retrieval and generation. The grader
asks the LLM to score each retrieved chunk's relevance to the question, in
`[0, 1]`, with strict Pydantic validation of its JSON. The graph routes on the
best grade against a configurable threshold (`RELEVANCE_THRESHOLD`):

- best grade >= threshold -> answer from the relevant local chunks
- otherwise -> try the web fallback
- web miss -> refuse explicitly, without calling the generator

Citation ids are validated against the retrieved set at the LLM boundary, so a
model cannot cite a chunk it never saw.

## Consequences

Gained:

- Stale or off-topic chunks stop silently reaching the generator.
- Refusal becomes a first-class outcome instead of a low-confidence answer.
- One threshold, configurable per deployment, replaces embedding-specific
  score tuning.

Given up:

- Latency. The grader is one extra LLM round trip per query. Based on typical
  chat-completion latency for short prompts, we expect roughly 400-800 ms added
  to p95 versus raw vector similarity. That is a design estimate, not a
  measurement: the stub evaluation cannot measure real model latency, and no
  real-model numbers are claimed here.
- Cost. One extra completion per query (grading) on top of generation.
- A new failure surface: malformed grader output. It is contained by strict
  validation and mapped to a typed 502 rather than a bad answer.

## Alternatives considered

- **Vector threshold only**: cheap, but uncalibrated across queries/models.
- **Cross-encoder reranker**: good relevance, but adds a model dependency and
  does not give the explicit refuse-or-fallback decision the product needs.
- **Hybrid retrieval only (RRF)**: improves recall, not precision on stale
  documents; it cannot decide that nothing is relevant.
