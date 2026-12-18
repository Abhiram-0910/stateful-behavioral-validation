# T6 Regression Reproduction Results

Summary of CPU behavioral reproduction trials for the 6 historical `ggml-org/llama.cpp` regressions on branch `feat/regression-repros`. Every command runs 3 fresh server sets (`--runs 3`) with greedy decoding (`temperature: 0.0`, `samplers: ["temperature"]`, `seed: 0`, `n_probs: 5`), saving full 128-token `generated_token_ids`, `logprobs`, and `top_logprobs` on all comparison sides alongside server logs and SHA-256 provenance.

> **Scope note:** Adding new regression candidates beyond the T6 set is tracked under **T7 (Rohan)**.

## Results Summary

| Candidate / PR | Variant / Model | Commit | Divergent runs (`/3`) | First divergent token | Margins (`b_marg` / `s_marg`, pre-div max diff) | Verdict / Notes | Exact command |
|---|---|---|---|---|---|---|---|
| **#10** (PR #30295) | Default (no shared BOS) · TinyLlama-1.1B Q4_K_M | Buggy `69f201a2051e` | `3/3` | idx `2` (`964` vs `1431`) | `0.6229` / `2.0926`, pre `0.0` | **reproduced** (`pin` overwrote busy `id_slot=0` mid-stream) | `uv run python -m regressions.10.repro --server-bin engines/69f201a2051e/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-10-v2/buggy.json --runs 3` |
| **#10** (PR #30295) | Default (no shared BOS) · TinyLlama-1.1B Q4_K_M | Fixed `23b0202a189c` | `0/3` | `—` | `—`, max `0.0` | **reproduced** (0/3 divergent on fix) | `uv run python -m regressions.10.repro --server-bin engines/23b0202a189c/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-10-v2/fixed.json --runs 3` |
| **#10** (PR #30295) | `--bos-prompts` · TinyLlama-1.1B Q4_K_M | Buggy `69f201a2051e` | `3/3` | idx `2` (`964` vs `1431`) | `0.6229` / `1.2052`, pre `0.0325` | Same busy-slot bug at idx `2` | `uv run python -m regressions.10.repro --server-bin engines/69f201a2051e/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-10-v2/buggy-bos.json --runs 3 --bos-prompts` |
| **#10** (PR #30295) | `--bos-prompts` · TinyLlama-1.1B Q4_K_M | Fixed `23b0202a189c` | `3/3` | idx `50` (`349` vs `350`) | `0.0023` / `0.0077`, pre `0.0804` | Razor-thin tie flip from 1-token shared BOS cache | `uv run python -m regressions.10.repro --server-bin engines/23b0202a189c/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-10-v2/fixed-bos.json --runs 3 --bos-prompts` |
| **#5** (PR #28498) | `-ctk q8_0 -ctv q8_0 -fa on` · TinyLlama-1.1B Q4_K_M | Buggy `e5983d67043b` | `a_vs_c`: `3/3` · `b_vs_c`: `3/3` | `a`: idx `0` (`4709` vs `29881`) · `b`: idx `8` (`29906` vs `29889`) | `a`: `1.3456` / `0.0178`, pre `null` · `b`: `0.0283` / `0.1534`, pre `0.0995` | **partly reproduced** (`a` restore HTTP `200`, `cache_n=242`, idx-0 corruption; `b` control hits q8_0 prefill split noise at `0.0283` margin) | `uv run python -m regressions.5.repro --server-bin engines/e5983d67043b/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-5/buggy.json --runs 3` |
| **#5** (PR #28498) | `-ctk q8_0 -ctv q8_0 -fa on` · TinyLlama-1.1B Q4_K_M | Fixed `210791069bf5` | `a_vs_c`: `0/3` · `b_vs_c`: `3/3` | `a`: `—` · `b`: idx `8` (`29906` vs `29889`) | `a`: `—`, max `0.0` · `b`: `0.0283` / `0.1534`, pre `0.0995` | `a` restore HTTP `400` (`incompatible key rotation (64 instead of 0)`), `cache_n=0`, exact match; `b` HTTP `200` (`cache_n=242`) matches buggy `b` noise | `uv run python -m regressions.5.repro --server-bin engines/210791069bf5/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-5/fixed.json --runs 3` |
| **#3** (PR #27530) | `-kvu -fa off -np 2` · TinyLlama-1.1B Q4_K_M | Buggy `a1de614ba37d` | `a_vs_c`: `3/3` · `b_vs_c`: `0/3` | `a`: idx `0` (`788` vs `12613`) · `b`: `—` | `a`: `0.3038` / `0.1437`, pre `null` · `b`: `—`, max `0.0` | **reproduced** (`a` corrupted restore HTTP `400` poisons KV cells; `b` clean restore HTTP `200` matches `0.0`) | `uv run python -m regressions.3.repro --server-bin engines/a1de614ba37d/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-3/buggy.json --runs 3` |
| **#3** (PR #27530) | `-kvu -fa off -np 2` · TinyLlama-1.1B Q4_K_M | Fixed `08618ff8e735` | `a_vs_c`: `0/3` · `b_vs_c`: `0/3` | `—` | `a`: max `0.0` · `b`: max `0.0` | **reproduced** (`a` HTTP `400` clears dirty K/V data; both `(a)` and `(b)` match `0.0`) | `uv run python -m regressions.3.repro --server-bin engines/08618ff8e735/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-3/fixed.json --runs 3` |
| **#6** (PR #14742) | `LLAMA_SET_ROWS=1`, 2-stream + no-shift control · TinyLlama-1.1B Q4_K_M | Buggy `01612b74090d` | `a_vs_c`: `3/3` · `b_vs_c`: `3/3` · `ctrl`: `0/3` | `a`: idx `0` (`450` vs `305`) · `b`: idx `0` (`450` vs `13`) · `ctrl`: `—` | `a`: `1.9963` / `0.0164`, pre `null` · `b`: `1.9963` / `0.9336`, pre `null` · `ctrl`: max `0.0` | **reproduced** (`a` `id_slot=1` unshifted; `b` `id_slot=0` overwritten by empty `s=1`; no-shift `ctrl` `0/3`, `0` shifts) | `uv run python -m regressions.6.repro --server-bin engines/01612b74090d/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-6-v2/buggy.json --runs 3` |
| **#6** (PR #14742) | `LLAMA_SET_ROWS=1`, 2-stream + no-shift control · TinyLlama-1.1B Q4_K_M | Fixed `d6fb3f6b49b2` | `a_vs_c`: `0/3` · `b_vs_c`: `0/3` · `ctrl`: `0/3` | `—` | `a`: max `0.0` · `b`: max `0.0` · `ctrl`: max `0.0` | **reproduced** (`a`, `b`, and no-shift `ctrl` all `0/3` at `0.0`) | `uv run python -m regressions.6.repro --server-bin engines/d6fb3f6b49b2/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-6-v2/fixed.json --runs 3` |
| **#1** (PR #30666) | TinyLlama-1.1B Q4_K_M (`n_swa=0`) | Buggy `7951f601e894` | `0/3` | `—` | max `0.0` | **not reproduced** (`n_swa=0`, `checkpoints_created_in_log=0`) | `uv run python -m regressions.1.repro --server-bin engines/7951f601e894/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-1/buggy.json --runs 3` |
| **#1** (PR #30666) | TinyLlama-1.1B Q4_K_M (`n_swa=0`) | Fixed `f174553e1621` | `0/3` | `—` | max `0.0` | **not reproduced** (`n_swa=0`, `checkpoints_created_in_log=0`) | `uv run python -m regressions.1.repro --server-bin engines/f174553e1621/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-1/fixed.json --runs 3` |
| **#1** (PR #30666) | Gemma 3 1B Q4_K_M (`n_swa=512`) | Buggy `7951f601e894` | `a_vs_c`: `3/3` · `b_vs_c`: `0/3` | `a`: idx `0` (`108` vs `67107`) · `b`: `—` | `a`: `0.5855` / `6.5261`, pre `null` · `b`: max `0.0` | **reproduced** (`a` restores unrelated `U[0]` checkpoint `n_tokens=1, cache_n=1`; healthy `b` control `0/3`, `0.0`) | `uv run python -m regressions.1.repro --server-bin engines/7951f601e894/cpu/bin/llama-server --model models/gemma-3-1b-it-Q4_K_M.gguf --out runs/repro-1-gemma3/buggy.json --runs 3` |
| **#1** (PR #30666) | Gemma 3 1B Q4_K_M (`n_swa=512`) | Fixed `f174553e1621` | `a_vs_c`: `0/3` · `b_vs_c`: `0/3` | `—` | `a`: max `0.0` · `b`: max `0.0` | **reproduced** (`a` erases stale checkpoint `a_ckpts_erased=1, cache_n=0`; healthy `b` control restores valid checkpoint `cache_n=1`, `0.0`) | `uv run python -m regressions.1.repro --server-bin engines/f174553e1621/cpu/bin/llama-server --model models/gemma-3-1b-it-Q4_K_M.gguf --out runs/repro-1-gemma3/fixed.json --runs 3` |
| **#9** (PR #32434) | Attempt 1 (`--lora-scale 1.0`) · TinyLlama-1.1B Q4_K_M + GGUF LoRA | Buggy `3574df84b776` | `a_vs_c`: `3/3` · `b_vs_c`: `0/3` | `a`: idx `35` (`29881` vs `299`) · `b`: `—` | `a`: `0.0324` / `0.0462`, pre `0.0828` · `b`: max `0.0` | **not reproduced at output level; fix visible in cache_n** (`a_cache_n=139`, `b_cache_n=0`) | `uv run python -m regressions.9.repro --server-bin engines/3574df84b776/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-9/buggy.json --runs 3` |
| **#9** (PR #32434) | Attempt 1 (`--lora-scale 1.0`) · TinyLlama-1.1B Q4_K_M + GGUF LoRA | Fixed `52975342ff6b` | `a_vs_c`: `3/3` · `b_vs_c`: `3/3` | `a`: idx `17` (`414` vs `269`) · `b`: idx `35` (`29881` vs `299`) | `a`: `0.4774` / `0.0282`, pre `0.0855` · `b`: `0.0324` / `0.0471`, pre `0.1173` | **not reproduced at output level; fix visible in cache_n** (`a_cache_n=1`, `b_cache_n=139`; quantized batch/BOS split noise flips `scale=1` ties) | `uv run python -m regressions.9.repro --server-bin engines/52975342ff6b/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-9/fixed.json --runs 3` |
| **#9** (PR #32434) | Attempt 2 (`--lora-scale 64.0 --ignore-eos`) · TinyLlama-1.1B Q4_K_M + GGUF LoRA | Buggy `3574df84b776` | `a_vs_c`: `3/3` · `b_vs_c`: `0/3` | `a`: idx `1` (`29966` vs `13`) · `b`: `—` | `a`: `0.4825` / `0.2639`, pre `0.0448` · `b`: max `0.0` | **reproduced** (`a_cache_n=139` restores wrong `scale=0` KV vs active `scale=64` baseline; `b_cache_n=0`) | `uv run python -m regressions.9.repro --server-bin engines/3574df84b776/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-9-v2/buggy.json --runs 3 --lora-scale 64.0 --ignore-eos` |
| **#9** (PR #32434) | Attempt 2 (`--lora-scale 64.0 --ignore-eos`) · TinyLlama-1.1B Q4_K_M + GGUF LoRA | Fixed `52975342ff6b` | `a_vs_c`: `0/3` · `b_vs_c`: `0/3` | `—` | `a`: pre max `0.2114` · `b`: pre max `0.1488` | **reproduced** (`a_cache_n=1` rejects wrong LoRA cache; `b_cache_n=139` reuses matching `scale=64` cache; 0/3 token divergences) | `uv run python -m regressions.9.repro --server-bin engines/52975342ff6b/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-9-v2/fixed.json --runs 3 --lora-scale 64.0 --ignore-eos` |

## Additional Investigation Details

### Candidate #6 (`PR #14742`): Why Stream-0 `(b)` Diverged & Clean No-Shift Control
At `01612b74090df592663cfa01f661c9628f403b59` (`src/llama-kv-cache-unified.cpp:1255-1267`):
```cpp
    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
```
PR #14742 changed `data[i]` to `data[s*cells.size() + i]`. Under `LLAMA_SET_ROWS=1`, `--parallel 2`, and `--kv-unified` omitted (`kv_unified = false`, `n_stream = 2`):
- In **`a` (`id_slot=1`)**, `s=1` writes stream 1's shifts into `data[0..255]`, leaving stream 1's slice `data[256..511]` unshifted.
- In **`b` (`id_slot=0`)**, `s=0` writes stream 0's shifts into `data[0..255]`, and then the `s=1` iteration (with empty `v_cells[1]`) overwrites `data[0..255]` with `0` (`cells.is_empty(i) ? 0 : ...`). Thus `(b)` is a stream-0 corruption victim of the exact same bug, not a healthy control.
- The added **no-shift multi-stream control** (`parallel=2, ctx_size=1024, id_slot=1` vs `parallel=1, ctx_size=512, id_slot=0`) logs `0` context shifts on both sides and matches `0/3` (`0.0` diff) on both `01612b74090d` and `d6fb3f6b49b2`.

### Candidate #9 (`PR #32434`): `--lora-scale` Sweep on Buggy `3574df84b776`
Single-server state-free `scale=0.0` vs `scale=S` comparison (`n_predict=64`) using `write_minimal_tinyllama_lora`:

| `--lora-scale` | First divergence idx | `b_marg` (`scale=0`) | `s_marg` (`scale=S`) | `lp0` (`scale=S`) | Output intact? |
|---|---|---|---|---|---|
| `1.0` | `35` | `0.0253` | `0.0324` | `-0.223` | Yes |
| `2.0` | `16` | `0.0579` | `0.1914` | `-0.212` | Yes |
| `4.0` | `16` | `0.0579` | `0.0368` | `-0.245` | Yes |
| `6.0` | `16` | `0.0579` | `0.1028` | `-0.195` | Yes |
| `8.0` | `17` | `0.4534` | `0.3524` | `-0.178` | Yes |
| `12.0` | `17` | `0.4534` | `0.7464` | `-0.197` | Yes |
| `16.0` | `17` | `0.4534` | `0.8869` | `-0.208` | Yes |
| `24.0` | `22` | `0.3539` | `0.8187` | `-0.160` | Yes |
| `32.0` | `2` | `1.0560` | `0.2886` | `-0.110` | Yes |
| `48.0` | `1` | `1.2689` | `0.2802` | `-0.138` | Yes |
| `64.0` | `1` | `1.2689` | `0.4825` | `-0.119` | Yes |

## Provenance Table

| Candidate | Side | Full 40-char `engine_commit` | `binary_sha256` | Model / LoRA SHA-256 |
|---|---|---|---|---|
| **#10** | Buggy | `69f201a2051ea9b9e9b50c3cc56afd9e2ae64414` | `1f04bbf9199d62cee381333302c5171dfdaa44406464c8ee38c7e3ab23622bf0` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#10** | Fixed | `23b0202a189c44a54625aadcb37a946dd1d6278d` | `3f3e957c8877d2523320234f43e98c9d1b0719d4af9f00194912d4aa0a5077af` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#5** | Buggy | `e5983d67043bf989e1d28e037951da559119f479` | `38f3c278d89d605f4586de0315ee8a27ac574b7c5bae0dd8535604b17978f6a6` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#5** | Fixed | `210791069bf5460bef3c09b982ee6f0aa9967404` | `53599f09891db5932eee82a4e09155d711b87d56bc44faa225705fd3dd8bbfa9` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#3** | Buggy | `a1de614ba37d0ee4028c82d71cbcfb47bf1c6938` | `6f7f0c84da682dfa6ec977713f75b446da9bf2249d064a2b75a52fc275d30c88` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#3** | Fixed | `08618ff8e735141d8e4e5be28e6d6af170e4757b` | `ef85d7bb00216c345c6fe274e21a424c1f6936773a6c9b0d3ffb5eb0bf501543` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#6** | Buggy | `01612b74090df592663cfa01f661c9628f403b59` | `449d2045e351f6698a0d655005219fdfa9bfef47eabdde393c3c6407ca5ee059` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#6** | Fixed | `d6fb3f6b49b27ef1c04cf5128e041f7e7dc03af` | `ef059be602da0f3ffd6e2f3f170bab93e5716ae5963023fbd32c5d59a7877a74` | TinyLlama `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |
| **#1** | Buggy | `7951f601e89494f2ed12dbd4eb52e254b8401197` | `5754404a074d0c3129ab9a2d40b13fd8445693ffa131b0e6ac3eedb035e0ad11` | TinyLlama `9fecc3b3cd76...` / Gemma 3 1B `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135` |
| **#1** | Fixed | `f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb` | `28f42662e605b2c7f220d6c7b7b420e10974076a455c4191287d8b79d74beda8` | TinyLlama `9fecc3b3cd76...` / Gemma 3 1B `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135` |
| **#9** | Buggy | `3574df84b776611928d9b227bf614be71fbb9849` | `aba9a7e278edc07975393bbd69b8256c3151cb5189735d7e6aa6d68bc84b9f24` | TinyLlama `9fecc3b3cd76...` / LoRA `084f4a8ac9ec8512152d48350710b148f052f6a5508dce0840947f20cc858ce6` |
| **#9** | Fixed | `52975342ff6b85127ff31930d39e36725fd08809` | `90c7a4ed69f02d0368ab6f2c6245f3005fb435ad9b4ae2f5161659010e12b63c` | TinyLlama `9fecc3b3cd76...` / LoRA `084f4a8ac9ec8512152d48350710b148f052f6a5508dce0840947f20cc858ce6` |

## Gemma 3 1B manifest row (for project lead)

Left `scripts/models.tsv` unchanged in PR #6 because protected `tests/unit/test_models_manifest.py` hardcodes the 3 original models.

```tsv
gemma-3-1b-it	Q4_K_M	ggml-org/gemma-3-1b-it-GGUF	f9c28bcd85737ffc5aef028638d3341d49869c27	gemma-3-1b-it-Q4_K_M.gguf	8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135
```

Size: `806058240` bytes (ungated HTTP 200 without `HF_TOKEN`).
