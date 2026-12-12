"""Immutable local model formats and worker precision contracts."""

COHERE_REVISION = "b1eacc2686a3d08ceaae5f24a88b1d519620bc09"
COHERE_MAX_INPUT_SECONDS = 35.0
COHERE_MAX_NEW_TOKENS = 1000
COHERE_TOKENS_PER_SECOND = 25
COHERE_DECODER_POSITIONS = 1024
ALIGNER_REVISION = "c07281df297b9905d24a508279258cccf987a064"
ALIGNER_MAX_INPUT_SECONDS = 300.0
ALIGNER_LIMIT_SOURCE = f"https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf/blob/{ALIGNER_REVISION}/README.md"
FAST_ENGINE = "scriptrs"
FAST_MODEL = "parakeet-v3"
FAST_ROUTE = f"local:{FAST_ENGINE}:cuda:{FAST_MODEL}"
FAST_DECODING = {"max_batch": 8, "vad": False, "precision": "fp16"}
FAST_WINDOW_SECONDS = 30
WHISPER_ENGINE = "faster-whisper"
ENGINES = (WHISPER_ENGINE, "cohere-transcribe", "qwen3-align", FAST_ENGINE)
MODEL_PINS = {
    FAST_ENGINE: ("avencera/parakeet-tdt-0.6b-v3-cuda", "01ffcdb65d1e0087f4f12bbe87f5413f9b429626"),
    "cohere-transcribe": ("CohereLabs/cohere-transcribe-03-2026", COHERE_REVISION),
    "qwen3-align": ("Qwen/Qwen3-ForcedAligner-0.6B-hf", ALIGNER_REVISION),
}
REQUIRED = {
    FAST_ENGINE: {"model.safetensors", "parakeet_vocab.json", "LICENSE"},
    "faster-whisper": {"model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"},
    "cohere-transcribe": {"model.safetensors", "config.json", "tokenizer.json", "tokenizer.model",
                          "tokenizer_config.json", "preprocessor_config.json", "processor_config.json",
                          "generation_config.json", "special_tokens_map.json", "configuration_cohere_asr.py",
                          "modeling_cohere_asr.py", "processing_cohere_asr.py", "tokenization_cohere_asr.py"},
    "qwen3-align": {"model.safetensors", "config.json", "processor_config.json", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja"},
}


def worker_module(engine):
    if engine == FAST_ENGINE:
        return "fast_worker"
    return "worker" if engine == WHISPER_ENGINE else "transformer_worker"


def profiles(engine):
    return ("cuda",) if engine == FAST_ENGINE else ("cuda", "cpu")


def compute_types(engine: str, profile: str) -> tuple[str, ...]:
    if engine == FAST_ENGINE:
        return ("float16",) if profile == "cuda" else ()
    if engine == WHISPER_ENGINE:
        return {"cuda": ("float16", "int8_float16"), "cpu": ("int8",)}[profile]
    return {"cuda": ("bfloat16",), "cpu": ("float32",)}[profile]


def window_seconds(chunks, sample_rate=16000):
    return max(((round(c.input_end * sample_rate) - round(c.input_start * sample_rate)) / sample_rate
                for c in chunks), default=0.0)
