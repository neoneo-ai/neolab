# Continuation chain (continue_from)

> **English** (this document) · **中文**: [continuation.md](continuation.md)

> **Mirror convention**: this file is the English mirror of [`continuation.md`](continuation.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

### Continuation chain (`continue_from`, E1 anchor primitives)

True continuity between segments: the **tail latent rows** of the previous segment are pinned into the next segment's conditioning rows
as a clean prefix (prefix pinning; isomorphic port of the source-side ComfyUI kernel v0.44.0), rather than hard-pasting a tail-frame
image as an anchor. Spec, criteria, and exit conditions in
[director-continuity-spike.en.md](director-continuity-spike.en.md); here only the request surface and the ledger are listed.

- **Record**: the tail latents produced by a segment + geometry/clock/identity metadata, content-addressed (record id =
  media-package hash) — renaming / moving / remuxing the finished video keeps the id; re-encoding invalidates it. Store discipline:
  fp16 packing + per-key max absolute error booked, non-finite values reject the save (`continuation_invalid`), atomic write,
  64 MiB cap, LRU keep 64, read side fail-closed (None = tail fallback). Root directory `NEO_CONTINUATION_ROOT`
  (default: `continuations/` alongside the registry cache).
- **Read side**: `continue_from` = record id or finished-video path; `chain_mp4s` walks the `prev` pointers back along the record chain
  to the head (missing record / missing segment / cycle: whatever is reachable counts). Geometry / clock / identity validation only
  passes with the same canvas and the same frame rate. Chain limits (≤8 segments, <10s segments ≤4) live in the caller; the engine only
  handles single-segment continuation.
- **Capability bit**: `capabilities.continuation` (H3 only); out of position = `capability_unsupported`.
  The family side has three more gates: `continuation_unsupported` (family capability gate) / `continuation_missing`
  (record does not exist / source file not on disk) / `continuation_invalid` (record lacks the latent grid).
- **Write side**: after the mp4 write succeeds, the family hook `save_continuation` → `metrics.continuation_record`
  (record id / path / `chain_full`); failure only warns + `metrics.continuation_record_error`,
  and does not break the job (the record is a cached byproduct; a missing record means the next segment falls back to the tail).
- **Chain full video**: the continuation shot's write side concatenates `<stem>.chain.mp4` in chain order (one re-encode pass); it is a
  first-class artifact that enters artifacts.
- **Query**: `GET /engine/continuation/record?name=` → `{record_id}` (finished-video name → record id;
  `null` = no record / evicted — the Web acts on this and does not show a dead button; engine restarts do not matter, the record is on disk).