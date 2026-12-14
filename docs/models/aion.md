# Aion Instruct

This fork supports `microsoft/Aion-1.0-Instruct-2.3B` (`AionInstructForCausalLM` in
Transformers, `aion` in GGUF). This is an adaptation of the community port, not
an independently developed implementation; see **Attribution and license** below.

## Architecture and compatibility

- Dense pre-RMSNorm decoder, SwiGLU FFN, grouped-query attention with per-head
  Q/K RMSNorm and optional output weights (otherwise tied to token embeddings).
- The 28-layer model has full attention at zero-based layers
  **2, 3, 4, 9, 13, 15, 16**; all other layers use a 2048-token sliding window.
  The exact irregular Boolean array is preserved in
  `aion.attention.sliding_window_pattern`, not replaced with a periodic interval.
- Full layers use YaRN, factor 16, original context 2048, theta 32000,
  beta-fast 32, beta-slow 1. Sliding layers use **unscaled default RoPE** at
  their own theta, with no YaRN ramp or attention multiplier.
- Head dimension is explicitly 128, **not** hidden size divided by query heads.
- Conversion rejects unknown/incomplete layer schedules, nonpositive windows,
  attention biases, non-SiLU activation, unsupported full/SWA RoPE types,
  missing `rope_theta` in either `full_attention` or `sliding_attention`,
  invalid YaRN factors/original context, and explicit YaRN attention factors or
  `truncate=false`. Both RoPE theta values must be explicitly supplied, finite,
  and positive; distinct full/sliding values are preserved rather than defaulted.
  The hybrid runtime requires at least one sliding layer;
  all-full configurations are rejected rather than reaching a cache assertion.
- The loader accepts Boolean or UINT32 per-layer arrays, requires exactly one
  flag per layer, and rejects scalar/short schedules and zero-sized windows.

The headers of these community files were inspected directly:

| Repository | File |
| --- | --- |
| [Xylolabs](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF) | `Aion-1.0-Instruct-2.3B-Q4_K_M.gguf` |
| [AtomicChat](https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-GGUF) | `Aion-1.0-Instruct-2.3B-AD-Q4_K_M.gguf` |

Both have architecture `aion`, identical `aion.*` metadata, the exact schedule
above, and the same 310 tensor names. Neither stores `output.weight`; both
require tied-embedding fallback. They differ in quantization, not architecture.
This header comparison is not a claim that every community quant has been
numerically validated.

## Build and run

From this checkout, configure **again** after adding the port: model source files
are discovered by CMake globbing. CPU-only build:

```sh
cmake -S . -B build-aion -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-aion --config Release --target llama-cli llama-server test-llama-archs -j 4
```

With Visual Studio, add `-A x64` when first configuring a new build directory.
On Windows multi-configuration generators the executables are under
`build-aion/bin/Release/`; on single-configuration generators use `build-aion/bin/`.
Download a file from one of the repositories above, then invoke its actual path:

```sh
./build-aion/bin/Release/llama-cli.exe \
  -m ./models/Aion-1.0-Instruct-2.3B-Q4_K_M.gguf \
  --jinja -ngl 0 -c 4096 -n 128 -p "Summarize: The meeting moved from Monday to Friday."

./build-aion/bin/Release/llama-server.exe \
  -m ./models/Aion-1.0-Instruct-2.3B-AD-Q4_K_M.gguf \
  --jinja -ngl 0 -c 4096 --host 127.0.0.1 --port 8080
```

Use the embedded Jinja chat template; it supplies the model-specific formatting.
Increase context up to 32768 if memory permits. No throughput or quality figures
are asserted here. These are usage examples, not benchmark results.

For an already downloaded Transformers checkpoint:

```sh
python convert_hf_to_gguf.py /path/to/Aion-1.0-Instruct-2.3B \
  --outfile ./models/Aion-1.0-Instruct-2.3B-F16.gguf --outtype f16
```

Install the repository's conversion requirements in your chosen Python environment.
The converter does not need to execute the model repository's custom Python code.

## Regression tests

```sh
python -m pytest tests/test_conversion_aion.py -q
ctest --test-dir build-aion -C Release -R '^test-aion$' --output-on-failure
# Equivalent direct runtime test (CPU only):
./build-aion/bin/Release/test-llama-archs.exe --aion --seed 1234
```

The Python tests round-trip actual GGUF metadata from a synthetic checkpoint and
exercise invalid configurations. The runtime test builds tiny random-weight GGUF
contexts, checks finite logits, compares BOOL versus UINT32 schedule encodings,
changes the nonperiodic mask, verifies that YaRN factor changes leave all-SWA
layers unchanged but affect a hybrid graph containing full-attention layers,
and checks malformed metadata rejection. These tests are not a full numerical
comparison against Microsoft's Transformers implementation.

For an opt-in smoke test using an already downloaded, trusted GGUF (no automatic downloads):

```sh
python tests/test-aion-integration.py \
  --server ./build-aion/bin/Release/llama-server.exe \
  --model ./models/Aion-1.0-Instruct-2.3B-Q4_K_M.gguf \
  --output ./build-aion/aion-integration.json --tools
```

This launches a temporary CPU-only server on loopback, checks short extraction,
retrieval across the 2048-token window, and optionally an OpenAI-format tool call.
No external tool is executed. The server is stopped after the test; the JSON and
sibling server log retain the actual responses. Use the single-configuration
binary path on Linux/macOS. `--expect-unsupported` is available for a negative
control against an unmodified upstream build.

## Recorded verification

Source commit `a62af2a5fe2909207917c2154f90431c57f8c1a3` was built and exercised
on Windows x64 with MSVC 19.44, CPU inference, four threads and a 4096-token
context. Model files were downloaded at pinned revisions and SHA-256 verified.
See [the sanitized measured responses and model hashes](aion-validation.json).

- Both Xylolabs `Q4_K_M` and AtomicChat `AD-Q4_K_M` returned `Friday` for the
  extraction test and `VIOLET` for the 2471-token retrieval prompt. The retrieval
  prompt crosses the model's 2048-token sliding window.
- The Xylolabs model additionally returned a parsed OpenAI-format `get_weather`
  call with `{"city":"Paris"}`. The tool was **not executed**.
- An unmodified build of upstream commit
  `bb22f878d0093ba2ee34f7bb8d5c1a3feec8b25b` rejected the actual Xylolabs GGUF as
  unknown architecture `aion`.
- Targeted Python converter/GGUF tests: **34 passed, 3 skipped**.
- Targeted CTest tests (`test-aion`, `test-chat-peg-parser`,
  `test-chat-auto-parser`, `test-chat-template`): **4 passed**.
- The broader `tests/test_conversion*.py gguf-py/tests` command had **72 passed,
  3 skipped, 8 failed, 177 subtests passed**. All eight failing FP8 test IDs also
  failed on the unmodified upstream checkout in this environment; there were no
  new failing IDs. This is **not** a claim of a clean full-suite run.

These are CPU smoke/regression tests, not a model-quality benchmark. CUDA/other
GPU backends, full 32768-token contexts and full Transformers logit parity have
not been qualified.

## Attribution and license

The initial converter, architecture registration, tensor layout and graph are
adapted from Xylolabs' published
[`aion-llama.cpp.patch`](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF/blob/main/aion-llama.cpp.patch)
(targeting llama.cpp `e4b620af19f02960dea7a3a81de7c5805aa3a333`).
AtomicChat's
[`aion-port.patch`](https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-GGUF/blob/main/aion-port.patch)
(targeting `bafa0420c1e57edf04d71587d32fe57d45df7b95`) was also reviewed for
compatibility. Credit for the community architecture support belongs to those
publishers; this fork adds current-API integration, validation and regression tests.

The model and reference implementation are by Microsoft:
[microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B).
Both community repositories publish the following MIT notice in their `LICENSE`;
it is retained here. llama.cpp's own MIT license remains in the repository root.

```text
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
