# Images

Whittle 9B reads images through Qwen3.5-9B's own vision tower, which ships as a separate mmproj GGUF. If you
only want text, you don't need it, and you save the memory it takes.

## The mmproj files

Both are on [Hugging Face](https://huggingface.co/literal-labs/whittle-9b-gguf), beside the model GGUF:

| File | Size | Notes |
| --- | --- | --- |
| `mmproj-whittle-9b-bf16.gguf` | 0.92 GB | the tower at 16 bits |
| `mmproj-whittle-9b-q8_0.gguf` | 0.62 GB | the same tower at 8 bits |

Both scored the same on A-OKVQA (below), so the 8-bit file is a reasonable choice on a Mac with little
memory.

Whittle 9B is gated. If you haven't downloaded it before, open
[its Hugging Face page](https://huggingface.co/literal-labs/whittle-9b-gguf), accept the licence, then log in
once with `hf auth login`.

```sh
hf download literal-labs/whittle-9b-gguf mmproj-whittle-9b-bf16.gguf --local-dir ~/models/whittle
```

## From the terminal

```sh
build/bin/llama-mtmd-cli -m ~/models/whittle/whittle-9b-WTG2_0.gguf \
  --mmproj ~/models/whittle/mmproj-whittle-9b-bf16.gguf \
  -ngl 99 -fa on -c 8192 --image photo.jpg -p "What is in this picture?"
```

`llama-mtmd-cli` needs the `-c`. Without it, the tool reserves a KV cache for the model's whole 262k-token
context, about 7.2 GB at 16 bits. Add the model, its compute buffers and the vision tower, and that is more
than Metal lets one process use on a 16 GB Mac. The request then fails with "Insufficient Memory"
(`kIOGPUCommandBufferCallbackErrorOutOfMemory`).

## From the server

```sh
build/bin/llama-server -m ~/models/whittle/whittle-9b-WTG2_0.gguf -c 8192 \
  --mmproj ~/models/whittle/mmproj-whittle-9b-bf16.gguf -ngl 99 -fa on --presence-penalty 1.5
```

Without `-c`, `llama-server` allocates the model's full 262,144-token context (about 13 GB), so set one. Send images as `image_url` parts in
a chat message, as with the OpenAI API, or attach them in the chat UI:

```sh
IMG=$(base64 -i photo.jpg)
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is in this picture?"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}]}]}'
```

## Image size

Each mmproj file stores the image size limits Whittle 9B was evaluated with:
`clip.vision.image_min_pixels` is 65,536 and `clip.vision.image_max_pixels` is 802,816. llama.cpp scales
each image into that range, so an image costs the same number of tokens here as in the
[Whittle engine](https://github.com/literal-labs/whittle-engine). Upstream's Qwen default allows images up
to about 4.2 megapixels, which costs far more tokens.

## Accuracy

On A-OKVQA (300 items), Whittle 9B in this fork scores 88.3% with either mmproj file. The same model
scores 87.0% in the reference evaluation. With 300 items, each score carries about 3.7 points of noise, so
the two agree.

llama.cpp resizes and normalises images with its own code, which is close to Qwen's image processor but not
bit-identical. The Whittle engine reproduces Qwen's processor exactly.
