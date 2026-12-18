# Decisions

Design decisions for the method and the paper, numbered so that specs, commits and pull requests
can cite them. A decision changes only through a pull request that edits this file.

| ID | Decision | Reason |
|---|---|---|
| D1 | Three stages. Stage 1 measures a null baseline: a noise band per configuration pair from state-free calibration runs. Stage 2 runs stateful probes and records each state event. Stage 3 finds the first divergent token and its margin, and calls a divergence expected only when the margin is inside the noise band and the rate test passes (`alpha = 0.01`, Bonferroni). T4 has the exact rules. | Divergence alone does not show a bug: healthy engines diverge at near-ties. |
| D2 | The rate test compares a group with the same pair's state-free calibration rate. | Different configuration pairs have different healthy noise. |
| D3 | Two kinds of pair: cross-configuration, and stateful turn vs state-free replay. | The replay needs no reference implementation. |
| D4 | Drive `llama-server` over HTTP, not through bindings. | That is how users meet the bugs, and it needs no engine change. |
| D5 | Core probes: P1 prompt-cache reuse, P2 context growth, P3 flash attention, P4 KV-cache quantization, P5 save and restore. Extended: P6 prefix cache, P7 parallel slots, P8 long generation. | They cover the kinds of state the engine keeps. |
| D6 | The first users are inference-engine maintainers. | They can act on a finding. |
| D7 | Two suites: `quick` (CPU, for CI) and `full`. | CI must stay fast. |
| D8 | Success bar: anomalous on the buggy commit and not on the fixed one for at least 5 historical regressions over at least 2 kinds of state; injected faults caught; negative controls clean. If fewer, report it plainly and make the determinism map the main contribution. Never lower the bar. | A method paper needs real bugs caught, not only synthetic ones. |
| D9 | Outcomes: CONSISTENT, EXPECTED, ANOMALOUS, ERROR, UNSTABLE, INPUT_MISMATCH, UNATTRIBUTED. | Every pair gets exactly one, with its evidence. |
| D10 | Detecting maliciously crafted quantizations is out of scope. CONSISTENT does not mean correct or safe. | The method compares an engine with itself. |
| D11 | Contributions: the method; its evaluation on real regressions and injected faults; a determinism map. | |
| D12 | Public repository; contributors work through pull requests from forks. | Reproducibility and review. |
| D13 | UML diagrams are drawn with a custom SVG kit. | |
| D14 | Engine pinned to llama.cpp `v1.1.1` (`1579b02545274244eb159d204218d8dfab37baf0`); configs are TOML. | Results must be reproducible. |
| D15 | One fresh server per case and repeat; one JSONL record per finished case; resume works per case. | Half a stateful sequence cannot be resumed. |
| D16 | Machine fingerprint: CPU model, GPU name and driver. Runs compare only on the same machine and engine commit. All paper numbers come from one laptop. | Numerical results depend on hardware. |
| D17 | Every server setting is explicit; `LLAMA_*` and `GGML_*` variables are removed; `--log-verbosity 4` always. | A setting left on auto makes runs incomparable. |
| D18 | Non-finite log-probs are kept as completed turns with their indexes. | They are a corruption signal, not a harness error. |
| D19 | Vulkan is not used in WSL. | WSL exposes only the `llvmpipe` CPU renderer. |
| D20 | Multi-turn history continues by token ids; model output is never re-tokenized. A probe turn needs evidence that its state was used, or it is `not_exercised`. | Re-tokenizing changes the input; an unused state proves nothing. |
| D21 | Codex and Claude Code share the work equally. Each task's spec is in the repository in enough detail for either to finish it alone. | Either tool can be unavailable. |
| D22 | Cross-configuration cases use fixed assistant replies, tokenized once, so every turn's prompt ids are identical across configurations. D20 still holds. | Without them, a divergence in the first turn made every later turn incomparable. |
