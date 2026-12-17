# Hy4-flash on Apple Silicon

| Workload on a 64 GB M1 Max | Decode (tok/s) | Prefill (tok/s) | Time to a checked edit |
| --- | ---: | ---: | ---: |
| 3 LiveCodeBench Hard repairs, all passed | **28.3** | **191.2** | 69.83–77.94 s each |
| 1 short booking edit, both runs passed | **57.7** | **210.9** | 6.67 s and 9.63 s |

The three hard repairs generated 5,444 tokens. The short edit generated 138 per run. Rates measure model work, while elapsed time includes startup and the agent’s checks. [See each run](docs/PERFORMANCE.md#hy4-on-m1-max).

Run a local coding agent or a streaming server on a **64 GB Apple Silicon Mac**. We tested on an M1 Max. The [model files](https://huggingface.co/ivp5/Hy4-flash-ds4-m1) use **110.69 GB of SSD space**. Allow extra space for the build. Use an arm64 terminal, Xcode Command Line Tools and Python 3.

[Both Mac models](README.md#choose-your-model) · [Switch to DeepSeek V4.1 Flash](docs/DEEPSEEK_M1.md)

## First run

```sh
git clone https://github.com/ivp5/ds4-m1.git
cd ds4-m1
make -j2 hy4-setup
make hy4-demo
```

The demo gives the agent a fresh random ticket in a settings file. It checks that the agent reads the file, edits only the requested setting and returns the ticket exactly. Inspect the directory it prints. The first Metal compilation and file reads can take longer than later requests.

- **Before downloading**, run `make hy4-plan` inside the clone to see the disk requirement. It works offline.
- **Already have the pack?** Set `export HY4_MODEL_DIR="/path/to/pack"` before setup and use the same setting when starting either command. Setup reuses the five files and checks their SHA-256 digests. `make -j2 hy4` builds only the programs.
- **Interrupted transfer?** Repeat `make -j2 hy4-setup`. It resumes partial downloads with `aria2c` if installed or the system `curl`. It fetches four files from this conversion and links [AngelSlim’s pinned second shard](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/c50d4dd30be42f2b91138e5731de0e2f32ad56b2/Hy4-flash-IQ2_AH-00002-of-00002.gguf) under the name the runner needs. Leave the link target on disk. See [sizes and hashes](hy4/release.json).

## Use the coding agent

```sh
./ds4-agent --hy4 --chdir /path/to/project
```

Use a disposable checkout first. **The agent can edit files directly.** `--chdir` picks a working directory and does not isolate the process. Changes remain on disk after you exit.

Type a request, or use `/read invoice.sql Fix the query to include accounts with zero payments.` to put a small local file in the first model call. Use `/clear` for a fresh conversation and `/quit` to release the worker. To run your own executable test after edits, add `--check /absolute/path/to/check --finish-on-check` at launch. The check runs in the project with no arguments. Keep the executable outside the editable directory.

For more reasoning, add `--think -c 8192 -n 3072`. The default context is 4,096 tokens including the prompt, tool results and reply. A larger context leaves less room for expert weights.

## Review a checked proposal

An out-of-order update can bring a cancelled booking back. Try the example below from the repository root. `--propose` checks a working copy in a new directory. The checker **executes generated Python**. Use an isolated environment and a trusted checker.

```sh
./ds4-agent --hy4 --propose examples/dispatch.py \
  --check examples/check_dispatch.py -n 768 \
  -p 'Fix the booking board. Only the highest revision of each booking counts, even when cancelled. Return active (start, booking) pairs in sorted order.'
```

The agent prints a `ds4-review.…` directory. On `PROPOSED`, the copy changed and passed four examples. `UNCHANGED` means the original passed. Either can happen without generation when the input or a supplied candidate already works. On failure, inspect the log and the staged file. The original stays in place.

Replace `ds4-review.XXXXXX` with the printed name. Review the diff, then run a separate check over 157,781 event histories.

```sh
diff -u examples/dispatch.py ds4-review.XXXXXX/dispatch.py
./examples/check_dispatch.py ds4-review.XXXXXX/dispatch.py
```

Keep your own final tests separate from the ones the agent sees. A passing example alone can hide a regression. For advanced workflows see `./ds4-agent --hy4 --help`. Use `--trial-file` only if you want to replace the original on success.

With `--propose --think`, the model can refer to line numbers. To leave time to write code, the worker reserves up to 1,408 tokens of the reply budget for the end of reasoning and the edit, with a ceiling of half the remaining space. Ordinary chat and server requests are unaffected.

## Serve a local client

Exit the agent, then start the server from the same checkout.

```sh
./ds4-server --hy4
```

Set the client base URL to `http://127.0.0.1:8000/v1` and the model to `hy4-flash`. Try a streaming request in a second terminal.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-flash","messages":[{"role":"user","content":"What is 71 modulo 8?"}],"max_tokens":32,"stream":true}'
```

The server handles one request at a time. It accepts text, chat, function tools and streaming. It returns tool calls to your client. Your client decides which to execute and sends back tool results. Include the conversation on each request. Stop with Ctrl-C.

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Check readiness and model ID |
| `POST /v1/chat/completions` | Send `messages`, optionally `tools` and `stream` |
| `POST /v1/completions` | Complete a plain `prompt` |

The default is greedy with thinking off. Use `reasoning_effort` for additional reasoning, or `temperature`, `min_p` and `seed` for sampling. Leave out `top_p`, `top_k`, `presence_penalty` and `ignore_eos`. This route is text-only. It supports the endpoints above, without the Responses or Anthropic APIs.

## Memory and timing

Put `--hy4` first in either command. Only one model worker can run at a time. The engine sizes the resident layers and shared expert cache at launch. It reads n-gram rows on demand and overlaps Metal work with SSD reads. Default placement adapts to other applications. A busy machine can be much slower.

If the process reports an engine lock, exit the other model first. If it reports memory pressure, close memory-heavy apps and restart with the default context. The worker reserves 4 GiB for macOS and stops if system swap reaches 4 GB or grows by 2 GB during the run. Compression alone does not end a run.

Set `HY4_PASSLOG=1` before the command to inspect prefill, generation and storage work. [See the M1 Max results and measurement method](docs/PERFORMANCE.md#hy4-on-m1-max).

## Credits and terms

This AI-assisted port builds on [ds4](https://github.com/antirez/ds4). See the [MIT license](LICENSE), [iris attribution](third_party/iris/LICENSE) and [additional terms](licenses/Apache-2.0.txt). Tencent produced the original model. [AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) published the source GGUF. The conversion changes 443 dense projections in the first shard and supplies the matching tensor lists and token mask. The second shard is unchanged. The [Tencent Hy License](licenses/Tencent-Hy-1.0.txt), including section 10, applies to model use and distribution. See [NOTICE](NOTICE) for the changes.
