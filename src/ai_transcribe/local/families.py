"""Immutable local model formats and worker precision contracts."""

COHERE_REVISION = "b1eacc2686a3d08ceaae5f24a88b1d519620bc09"
COHERE_MAX_INPUT_SECONDS = 35.0
COHERE_MAX_NEW_TOKENS = 1000
COHERE_TOKENS_PER_SECOND = 25
COHERE_DECODER_POSITIONS = 1024
ALIGNER_REVISION = "c07281df297b9905d24a508279258cccf987a064"
ALIGNER_MAX_INPUT_SECONDS = 300.0
ALIGNER_LIMIT_SOURCE = f"https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf/blob/{ALIGNER_REVISION}/README.md"
ENGINES = ("faster-whisper", "cohere-transcribe", "qwen3-align")
MODEL_PINS = {
    "cohere-transcribe": ("CohereLabs/cohere-transcribe-03-2026", COHERE_REVISION),
    "qwen3-align": ("Qwen/Qwen3-ForcedAligner-0.6B-hf", ALIGNER_REVISION),
}
REQUIRED = {
    "faster-whisper": {"model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"},
    "cohere-transcribe": {"model.safetensors", "config.json", "tokenizer.json", "tokenizer.model",
                          "tokenizer_config.json", "preprocessor_config.json", "processor_config.json",
                          "generation_config.json", "special_tokens_map.json", "configuration_cohere_asr.py",
                          "modeling_cohere_asr.py", "processing_cohere_asr.py", "tokenization_cohere_asr.py"},
    "qwen3-align": {"model.safetensors", "config.json", "processor_config.json", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja"},
}


def compute_types(engine: str, profile: str) -> tuple[str, ...]:
    if engine == "faster-whisper":
        return {"cuda": ("float16", "int8_float16"), "cpu": ("int8",)}[profile]
    return {"cuda": ("bfloat16",), "cpu": ("float32",)}[profile]


def window_seconds(chunks, sample_rate=16000):
    return max(((round(c.input_end * sample_rate) - round(c.input_start * sample_rate)) / sample_rate
                for c in chunks), default=0.0)
