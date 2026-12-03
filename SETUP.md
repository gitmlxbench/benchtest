# First setup on any Apple Silicon Mac

This is the Setup tab as a written walkthrough. Every step can be done from
the tab (Download and Install buttons, each after a confirm) or from your
own Terminal with the commands below. benchtest itself never downloads
anything during a benchmark; only the steps you confirm here reach the
internet.

Start the server first: `./install.sh`, then `python3 server.py`, then open
http://localhost:7090 and choose **Setup**.

## 1. Know your Mac

The Setup tab reads these for you. In Terminal:

```bash
sysctl -n machdep.cpu.brand_string      # chip, e.g. Apple M4 Pro
sysctl -n hw.memsize | awk '{print $1/1073741824 " GB"}'
system_profiler SPDisplaysDataType | grep "Total Number of Cores"   # GPU cores
df -h ~/.cache/huggingface               # free disk where models go
```

Two numbers matter most:

- **Memory** decides which models fit. The model's weights, the engine and
  the context for every user all live in unified memory. macOS lets the GPU
  use roughly 75% of RAM on 16–32 GB Macs, 85% at 48 GB and 95% from 64 GB.
- **Memory bandwidth** mostly decides how fast a model generates text.

| Chip | Bandwidth (GB/s) | Chip | Bandwidth (GB/s) |
|---|---|---|---|
| M1 | 68 | M3 Max | 300 / 400 |
| M1 Pro | 200 | M3 Ultra | 819 |
| M1 Max | 400 | M4 | 120 |
| M1 Ultra | 800 | M4 Pro | 273 |
| M2 | 100 | M4 Max | 410 / 546 |
| M2 Pro | 200 | M5 | 153 |
| M2 Max | 400 | M5 Pro | 307 |
| M2 Ultra | 800 | M5 Max | 460 / 614 |
| M3 | 100 | | |
| M3 Pro | 150 | | |

Max chips with two figures: the lower one is the version with fewer GPU
cores.

## 2. Pick models for your memory

The Setup tab picks the largest tier your Mac fits; you can choose a
smaller one. The list lives in [`catalog/models.json`](catalog/models.json).
Pull requests that add models or tiers are welcome.

| Memory | Model | Engines | Benchmarked by benchtest |
|---|---|---|---|
| 16–24 GB | Qwen3-8B, 4-bit (~4.4 GB MLX, ~5 GB GGUF) | OMLX, MLX-VLM, MLX-Serve, llama.cpp (no MTP for this size) | not yet |
| 32–36 GB | Qwen3.8-27B, 4-bit (~16–17 GB) | OMLX, MLX-VLM (MTP draft), MLX-Serve, llama.cpp (MTP head) | not yet |
| 48–96 GB | Qwen3.8-27B, 8-bit (~28 GB) | all five, each with MTP | yes |
| 128 GB and up | Qwen3.8-Flash-Next (~100 GB MLX, ~76 GB MTPLX, ~111 GB GGUF) | all five, each with MTP | yes |

Engines that use the same repo share one download. Every model goes to your
Hugging Face cache (`~/.cache/huggingface/hub`), which every engine reads.

Commands, per tier (install the `hf` command first: `python3 -m pip install -U "huggingface_hub[cli]"`):

```bash
# 16-24 GB
hf download Qwen/Qwen3-8B-MLX-4bit
hf download Qwen/Qwen3-8B-GGUF --include "*Q4_K_M*"

# 32-36 GB
hf download mlx-community/Qwen3.8-27B-4bit
hf download mlx-community/Qwen3.8-27B-MTP-4bit            # MLX-VLM's MTP draft
hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*"
hf download unsloth/Qwen3.8-27B-GGUF MTP/mtp-Qwen3.8-27B-Q4_0.gguf

# 48-96 GB
hf download Jundot/Qwen3.8-27B-oQ8e-mtp                    # OMLX
hf download Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality   # MTPLX, MLX-VLM, MLX-Serve
hf download mlx-community/Qwen3.8-27B-MTP-8bit             # MLX-VLM's MTP draft
hf download Jackrong/Qwen3.8-27B-MTP-GGUF --include "*Q8_0*"

# 128 GB and up
hf download Jundot/Qwen3.8-Flash-Next-oQ4e-mtp             # OMLX, MLX-VLM, MLX-Serve
hf download Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "*UD-Q4_K_XL*"
hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
```

## 3. Install the engines and harnesses you want

You don't need all of them: one engine and the raw harness is enough for a
first run. The Setup tab shows what is installed and its version.

| Engine | Install | Links |
|---|---|---|
| OMLX | download the app and open it once | [omlx.ai](https://omlx.ai) |
| MTPLX | `brew tap youssofal/mtplx && brew install mtplx` | [github](https://github.com/youssofal/MTPLX) |
| MLX-Serve | `brew tap ddalcu/mlx-serve && brew install mlx-serve` | [github](https://github.com/ddalcu/mlx-serve) |
| MLX-VLM | `python3 -m pip install -U mlx-vlm` | [github](https://github.com/Blaizzy/mlx-vlm) |
| llama.cpp | `make llama-unsloth` (Unsloth's build, into `engines/`) | [releases](https://github.com/unslothai/llama.cpp/releases) |

| Harness | Install | Links |
|---|---|---|
| pi | `npm install -g @earendil-works/pi-coding-agent` | [github](https://github.com/earendil-works/pi) |
| opencode | `npm install -g opencode-ai` | [opencode.ai](https://opencode.ai) |
| Aider | `python3 -m pip install -U aider-chat` | [aider.chat](https://aider.chat) |
| hart | bundled | [`hart/`](hart/) |

Homebrew ([brew.sh](https://brew.sh)) is needed for MTPLX, MLX-Serve and
Node.js (`brew install node`, for pi and opencode). Its installer asks for
your password, so the Setup tab only links to it.

## 4. Use the models and do a first run

In the Setup tab, tick the engines whose model is downloaded and whose engine
is installed, then **Use these models**. That saves them as a model set
(`wizard-<tier>` in `config.json`) and makes it active. **Use them and start
a first run** also starts a short run: those engines with raw plus one
installed agent, on Tetris and the two speed probes, at the Thinking
level set in the Run tab (Medium unless you change it). It takes roughly 20
minutes per engine with an agent (about 7 without), depending on the Mac.

From there, the Run tab runs everything else. A full run of every task,
engine and harness takes many hours; start with the tasks you care about.

## Sharing your results

Results from Macs other than an M5 Max with 128 GB are what make benchtest
useful to everyone. See [Contributing results](README.md#contributing-results--run-it-on-your-mac).
