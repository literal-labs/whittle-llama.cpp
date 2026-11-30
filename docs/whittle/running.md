# Running Whittle 9B

Whittle 9B runs in the usual llama.cpp tools. This page covers the settings that matter for this model.
The commands assume you have [built the fork](build.md) and downloaded `whittle-9b-WTG2_0.gguf` into
`~/whittle-bench/models/` (see the [quick start](../../README.md#download-the-model)).

## In the terminal

```sh
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa on --presence-penalty 1.5
```

That starts an interactive chat. To ask one question and exit, add `-p "your question" -st`.

`-ngl 99` puts every layer on the GPU. `-fa on` turns on flash attention, which the Whittle benchmarks use.

## As a server

```sh
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -c 8192 -ngl 99 -fa on --presence-penalty 1.5
```

Open <http://localhost:8080> for the chat UI, or call the OpenAI-compatible API:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is a ternary weight?"}]}'
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")

reply = client.chat.completions.create(
    model="whittle-9b",
    messages=[{"role": "user", "content": "What is a ternary weight?"}],
)
print(f"{reply.choices[0].message.content}")
```

`llama-server` serves whichever model it loaded, so the `model` field can be any string. Upstream's
[server README](../../tools/server/README.md) lists every endpoint and option.

## Sampling

The GGUF stores the sampling that Qwen3.5-9B's model card recommends for thinking mode, and llama.cpp uses
it unless you pass other values. GGUF has no key for a presence penalty, so pass that yourself.

| Mode | temperature | top-p | top-k | min-p | presence penalty |
| --- | --- | --- | --- | --- | --- |
| Thinking (stored in the GGUF) | 1.0 | 0.95 | 20 | 0 | 1.5, pass `--presence-penalty 1.5` |
| Thinking off | 0.7 | 0.8 | 20 | 0 | 1.5 |

Don't use greedy decoding (`--temp 0`) in thinking mode: the model tends to repeat itself until it runs out
of tokens.

## Thinking on and off

Whittle 9B reasons before it answers by default. To turn that off:

```sh
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa on \
  --reasoning off --temp 0.7 --top-p 0.8 --presence-penalty 1.5
```

To keep thinking but cap its length, pass `--reasoning-budget` with a number of tokens. Both flags work on
`llama-cli` and `llama-server`.

## Thinking budget

By default, `llama-server` lets the model think for as long as it likes, up to the context size. The
[Whittle engine](https://github.com/literal-labs/whittle-engine)'s server instead offers efforts: off, low,
medium (its default), high and max (no limit). Low, medium and high each cap the thinking and keeps 2,048 tokens in reserve for the answer:

| Effort | Thinking budget | Reply cap |
| --- | --- | --- |
| low | 8,192 | 10,240 |
| medium (the engine's default) | 47,104 | 49,152 |
| high | 79,872 | 81,920 |

Medium and high are 48k- and 80k-token replies less the answer reserve. Low is for a quick think.

To serve the way the engine does at medium, give `llama-server` the budget, the reply cap, a context with
room for both, and Qwen's own wording for ending the thinking early:

```sh
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa on --presence-penalty 1.5 \
  -c 98304 -ctk q8_0 -ctv q8_0 -n 49152 --reasoning-budget 47104 \
  --reasoning-budget-message $'\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n'
```

The `$'...'` quoting works in bash and zsh.

Each request can set its own budget with `thinking_budget_tokens` and its own cap with `max_tokens`, up to
high's 79,872 and 81,920. The 96k context holds that alongside a 16k-token prompt. With the 8-bit KV cache
(`-ctk q8_0 -ctv q8_0`), that context takes about 1.4 GB, against 2.7 GB at 16 bits. On an 8 GB Mac, use
`-c 65536`, which is enough for medium.

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Plan a three-day trip to Lisbon."}],
       "thinking_budget_tokens": 8192, "max_tokens": 10240}'
```

`reasoning_effort` doesn't set a budget here. `llama-server` passes it to the chat template, and Qwen's
template ignores it.

## Speculative decoding with the MTP head

The GGUF includes Whittle 9B's multi-token-prediction (MTP) head, which drafts the next token so that one
pass can check two. Turn it on with:

```sh
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa on \
  --presence-penalty 1.5 --spec-type draft-mtp --spec-draft-n-max 1
```

On an M5 MacBook Pro, `llama-cli` decodes greedily at 50.2 tokens a second with the MTP head, where
`llama-bench` measures 42.1 without it ([Benchmarks](benchmarks.md#speed)). Drafting two tokens
(`--spec-draft-n-max 2`) is no faster than not drafting yet.

With MTP on, greedy output can differ slightly from greedy output without it. The batch that checks the
draft runs different attention and DeltaNet kernels from a one-token step, so near-ties can go either way.

## Memory and context length

The model file is 2.5 GB. The rest of the memory goes on the KV cache, which grows with the context
length. The model supports a 262,144-token context, and a full-length cache at 16 bits takes about 7.2 GB.

Without `-c`, `llama-server` allocates the full 262,144-token context, about 13 GB in all. If a tool runs out
of memory on a smaller Mac (Metal reports "Insufficient Memory"), set the context yourself with `-c`, for
example `-c 8192`.
[Images](images.md) has the case where this bites most often.
