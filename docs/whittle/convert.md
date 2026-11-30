# Converting a model

You don't need this page to run Whittle 9B: the GGUF and the mmproj files are ready to download from
[Hugging Face](https://huggingface.co/literal-labs/whittle-9b-gguf). It is for checking how they were made, or for
converting a Whittle checkpoint yourself.

## The model GGUF

Whittle models ship as a `.whittlebin`, the format the [Whittle engine](https://github.com/literal-labs/whittle-engine)
and [whittle-web](https://github.com/literal-labs/whittle-web) read. `convert_whittlebin_to_gguf.py` turns
one into a GGUF for this fork.

Install the converter's Python packages once:

```sh
python3 -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
```

The converter also needs a folder with the model's `config.json`, `tokenizer.json` and
`tokenizer_config.json`. Whittle 9B shares its tokenizer with
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), so that model's files work. Any folder will do;
these commands use `~/models/Qwen3.5-9B`:

```sh
hf download Qwen/Qwen3.5-9B config.json tokenizer.json tokenizer_config.json --local-dir ~/models/Qwen3.5-9B
```

Download the whittlebin from [literal-labs/whittle-9b](https://huggingface.co/literal-labs/whittle-9b). It is
gated like the GGUF: open that page, accept the licence, then log in once with `hf auth login`.

```sh
hf download literal-labs/whittle-9b whittle-9b-WTG2_0.whittlebin --local-dir ~/models/whittle
```

Then convert:

```sh
python3 convert_whittlebin_to_gguf.py ~/models/whittle/whittle-9b-WTG2_0.whittlebin \
  --hf-dir ~/models/Qwen3.5-9B --outfile ~/models/whittle/whittle-9b-WTG2_0.gguf
```

| Option | What it does |
| --- | --- |
| `--hf-dir` | the folder with `config.json`, `tokenizer.json` and `tokenizer_config.json` (required) |
| `--outfile` | where to write the GGUF (required) |
| `--name` | the GGUF's `general.name` (default `Whittle 9B`) |
| `--no-mtp` | leave out the MTP head, for a whittlebin that has none |
| `--verbose` | log every tensor |

The converter writes the hyperparameters and vocabulary exactly as upstream's `convert_hf_to_gguf.py` does
for Qwen3.5, and copies the weights from the whittlebin bit for bit. It also stores the model card's
thinking-mode sampling as the GGUF's defaults (`general.sampling.*`). [The weight format](format.md)
describes how each tensor is laid out.

## The mmproj files

The vision tower is Qwen3.5-9B's own and needs no Whittle code. The mmproj files are upstream's conversion
of it:

```sh
python3 convert_hf_to_gguf.py ~/models/Qwen3.5-9B --mmproj --outtype bf16 --outfile mmproj-whittle-9b-bf16.gguf
```

The published files then carry two extra metadata keys, `clip.vision.image_min_pixels` (65,536) and
`clip.vision.image_max_pixels` (802,816), so that images cost the same number of tokens as in the Whittle
engine. [Images](images.md#image-size) explains why. For this you need the full Qwen3.5-9B checkpoint, not
only the three files above.
