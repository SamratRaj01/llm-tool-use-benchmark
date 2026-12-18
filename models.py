"""The models in the experiment. To swap a size, change a tag here or pass any Ollama tag directly.

    python models.py        # list the sizes and show which are installed

All sizes use the same family AND the same quantization (nvfp4), so size is the main difference.
Plain tags such as `qwen3.5:2b` may use a different quantization, so avoid mixing them in.
"""

from __future__ import annotations

MODELS = {
    "tiny": "qwen3.5:0.8b-nvfp4",
    "small": "qwen3.5:2b-nvfp4",
    "medium": "qwen3.5:4b-nvfp4",
    "big": "qwen3.5:9b",  # the installed build of this tag is nvfp4
}


def resolve(name: str) -> str:
    """Turn 'small' into its Ollama tag; leave any other name unchanged."""
    return MODELS.get(name, name)


def main() -> None:
    import ollama

    installed = {m.model for m in ollama.list().models}
    for alias, tag in MODELS.items():
        if tag in installed:
            d = ollama.show(tag).details
            status = f"installed  {d.parameter_size}  {d.quantization_level}"
        else:
            status = f"missing    ollama pull {tag}"
        print(f"{alias:<7} {tag:<20} {status}")


if __name__ == "__main__":
    main()
