# T3: Stateful probes and state-free replay

**Owner:** Abhiram · **Branch:** `feat/stateful-probes`

## Goal

`sbv run` drives one server through a sequence that builds up state, then replays every turn in
a fresh process without that state. The pair is what later statistics judge. Still no verdicts.

## Build

1. **Steps.** A case becomes an ordered list of steps: `complete`, `save`, `restore`, `erase`
   and `restart`. Existing one-turn T1 configs keep working.
2. **Continuation by token IDs.** A later turn's prompt is the exact token IDs so far, prompt
   and generated, plus the new text's tokens. Never rebuild the history from text, because
   re-tokenizing can change the input.
3. **State-free replay.** For each stateful turn, send the same prompt token IDs in one request
   to a fresh server with prompt caching off. Store it as its own record, linked to the turn.
   Each turn is replayed from what the stateful run actually sent, so one early divergence does
   not spoil the later comparisons.
4. **Core probes.** P1 multi-turn cache reuse. P2 context growth across the micro-batch, batch
   and context limits, with context shift on. P3 flash attention off against on. P4 KV-cache
   type `f16` against `q8_0`. P5 save, erase or restart, restore, continue. P3 and P4 are
   configuration axes run over the P1 sequence.
5. **Proof that the state was exercised.** Each stateful turn records evidence that its
   mechanism really ran, such as `timings.cache_n` above 0, `n_restored` above 0 or the server's
   context-shift log line. Do not use `tokens_cached`. Without evidence the turn is marked
   `not_exercised`, because a probe that never triggers its state proves nothing.
6. **Slot-file fault.** An optional step that corrupts chosen bytes of a saved slot file between
   save and restore, recording offset, old and new values. Both outcomes, rejected or accepted,
   are results.
7. **Report.** `sbv report` pairs each stateful turn with its replay and prints the first
   divergent token, the log-probability margin there, and the `not_exercised` count.

## Constraints

- Resume stays per case: an interrupted sequence restarts from its first step.
- A context shift removes tokens from the middle, so a replay of the full history is not
  equivalent. The plan must say what P2 replays after a shift, based on the engine source.
- A quantized V cache requires flash attention in the pinned engine, so P4 must fix it to `on`.

## Acceptance criteria

- [ ] CI is green and the T1 configs give the same tokens as before
- [ ] P1 to P5 run on CPU and CUDA with TinyLlama Q4_K_M
- [ ] Every probe has at least one turn with evidence that its state was exercised
- [ ] Each probe runs twice, and the two runs are compared
- [ ] Stateful against replay results are reported as found, with no claim about the cause
- [ ] Killing a run in the middle of a multi-turn case and resuming gives a complete run
- [ ] One corrupted slot file has been restored, and the engine's response is recorded

## Not in this task

Verdicts and statistics (T4), parallel slots and LoRA (decided after T6), model bit flips (T4).
