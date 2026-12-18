# Models

`scripts/models.tsv` pins every model file the project uses: repository, revision, filename
and SHA-256. Revisions and hashes were read from the Hugging Face API
(`/api/models/<repo>` and `/api/models/<repo>/tree/<revision>`) on 2026-12-16.

```bash
scripts/download_models.sh tinyllama-1.1b-chat Q4_K_M   # the only file T1 needs
```

The script downloads to `models/<filename>.part`, checks the SHA-256 and renames the file
only if it matches.

## Sources

| Model | Quantizations | Repository |
|---|---|---|
| TinyLlama-1.1B-Chat v1.0 | Q8_0, Q4_K_M | <https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF> |
| TinyLlama-1.1B-Chat v1.0 | F16 (converted locally) | <https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0> |
| Qwen2.5-1.5B-Instruct | F16, Q8_0, Q4_K_M | <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF> |
| Llama-3.2-3B-Instruct | F16, Q8_0, Q4_K_M | <https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF> |
| Gemma 3 1B IT (added 2026-12-18, sliding-window attention for T6 #1) | Q4_K_M | <https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF> |

Llama-3.2-3B-Instruct at F16 is 6,433,687,840 bytes. It does not fit in the 6 GB of VRAM on
the development laptop, so it is listed but not runnable there.

## Converting TinyLlama to F16

The TinyLlama GGUF repository has no F16 file. It can be produced from the safetensors
weights with the converter from the pinned engine source.

**These steps have not been run**, so the SHA-256 of the output is `unverified` in the
manifest and `download_models.sh` refuses the row. Record the hash in the manifest after
running them.

```bash
# engines/1579b0254527/src is created by scripts/build_at_commit.sh v1.1.1 <backend>
src=engines/1579b0254527/src
python -m venv .venv-convert
.venv-convert/bin/pip install -r "$src/requirements/requirements-convert_hf_to_gguf.txt" huggingface_hub
.venv-convert/bin/hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --revision fe8a4ea1ffedaf415f4da2f062534de366a451e6 --local-dir models/tinyllama-hf
.venv-convert/bin/python "$src/convert_hf_to_gguf.py" models/tinyllama-hf \
  --outtype f16 --outfile models/tinyllama-1.1b-chat-v1.0.F16.gguf
sha256sum models/tinyllama-1.1b-chat-v1.0.F16.gguf
```
