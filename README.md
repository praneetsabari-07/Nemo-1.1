# Nemo-1.1

**Nemo 1.1** is a custom QLoRA fine-tuned 4B AI assistant created by **Praneet Sabari**. It runs in **~3 GB VRAM** on a Google Colab T4 GPU and combines a 4-bit quantized language model with **real-time DuckDuckGo web search**, **clickable source citations**, and a **token-streaming Gradio chat interface**.

---

## Key Features

- **4-Bit Quantized 4B Engine:** Loads `Qwen/Qwen3-4B-Instruct-2507` using `BitsAndBytesConfig` (`nf4` 4-bit quantization with double quantization) and `bfloat16` (on L4/A100) or `float16` (on T4).
- **QLoRA Identity Fine-Tuning:** Fine-tunes the base model in-notebook using PEFT LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`) with assistant-only loss masking (`-100` on prompt tokens) so the assistant consistently identifies as **Nemo 1.1** by **Praneet Sabari**.
- **Real-Time Web Search (`ddgs`):** Supports three search modes (`Auto`, `Always On`, `Off`). In `Auto` mode, keyword heuristics automatically trigger a live DuckDuckGo search for current events, prices, weather, news, or recent releases.
- **Clickable Source Citations:** Appends formatted markdown links (`--- **Sources searched by Nemo 1.1:**`) at the end of web-augmented responses while stripping previous source footers from conversation history to save context tokens.
- **Token-Streaming Gradio UI:** Uses `TextIteratorStreamer` on a background `Thread` to stream tokens live into a `gr.ChatInterface` with a public `share=True` HTTPS link.

---

## Tech Stack

| Component | Library / Model |
| :--- | :--- |
| Base Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Quantization | `bitsandbytes` (4-bit NF4, double quant) |
| Fine-Tuning | `peft` (QLoRA) |
| Inference & Streaming | `transformers` (`TextIteratorStreamer`), `accelerate`, `torch` |
| Live Web Search | `ddgs` (DuckDuckGo Search) |
| Web Interface | `gradio` (`gr.ChatInterface`) |

---

## Notebook Walkthrough (`Nemo1_1.ipynb`)

1. **Cell 0 — Environment & GPU Check:** Installs `transformers`, `accelerate`, `bitsandbytes`, `peft`, `ddgs`, and `gradio`, then verifies CUDA availability and prints GPU name and total VRAM.
2. **Cell 1 — Model Loading:** Downloads and loads `Qwen/Qwen3-4B-Instruct-2507` in 4-bit NF4 quantization with `device_map="auto"` and reports active GPU VRAM usage.
3. **Cell 2 — QLoRA Identity Fine-Tuning:** Prepares the 4-bit model with `prepare_model_for_kbit_training`, applies LoRA adapters, tokenizes `IDENTITY_SAMPLES` with assistant-only loss masking, and runs the fine-tuning loop.
4. **Cell 3 — Web Search & Citation Helpers:** Implements `should_search_web` and `run_web_search` (up to 5 results via `ddgs`) to build `[LIVE WEB SEARCH RESULTS]` context and clickable markdown source footers.
5. **Cell 4 — Streaming Chat Engine:** Defines `nemo_chat_stream`, which handles search triggering, keeps the last 6 conversation turns (`history[-12:]`), formats prompts via `tokenizer.apply_chat_template`, and streams tokens with `top_p=0.8`, `top_k=20`, and `repetition_penalty=1.08`.
6. **Cell 5 — Gradio Launch:** Configures `gr.ChatInterface` with example prompts and launches the queued app with `share=True`.

---

## Getting Started (Google Colab)

1. Open `Nemo1_1.ipynb` in **Google Colab**.
2. Set the runtime to **GPU** (`Runtime` -> `Change runtime type` -> **T4 GPU**).
3. Run all cells sequentially from top to bottom.
4. Once Cell 5 finishes, open the generated `gradio.live` public URL to chat with **Nemo 1.1**.

---

## UI Settings

Inside the **Model & Web Search Settings** accordion in Gradio, you can adjust:

- **Web Search Mode:** `Auto` (default), `Always On`, or `Off`
- **Temperature (Creativity):** `0.1` to `1.2` (default `0.7`)
- **Max Response Length (Tokens):** `128` to `1536` (default `768`)
