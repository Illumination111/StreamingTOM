"""Load the native streaming policy for StreamingBench."""

from .qwen_stream import QwenStreamAdapter, StreamConfig


def load(*, model_path, device, max_new_tokens, config=None):
    """Return an adapter with open_stream, push_frames, answer and close_stream."""
    settings = dict(config or {})
    settings.update(device=device, max_new_tokens=max_new_tokens)
    if model_path is not None:
        settings["model_path"] = str(model_path)
    return QwenStreamAdapter.load(StreamConfig(**settings))
