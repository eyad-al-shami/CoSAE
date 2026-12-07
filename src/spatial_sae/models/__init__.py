from .image_encoder import ImageEncoder


def __getattr__(name: str) -> object:
    """Load the SAE trainer only when requested."""
    if name == "SpatialMatryoshkaBatchTopKTrainer":
        from .matryoshka_batch_top_k import SpatialMatryoshkaBatchTopKTrainer

        return SpatialMatryoshkaBatchTopKTrainer
    raise AttributeError(name)


__all__ = ["ImageEncoder", "SpatialMatryoshkaBatchTopKTrainer"]
