"""Remote zoo source for
`Mistral-Multimodal-Embed-1B <https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B>`_.

FiftyOne imports this package from its model zoo directory and calls
:func:`download_model` once, then :func:`load_model` for every load. Register
the source with::

    import fiftyone.zoo as foz

    foz.register_zoo_model_source(
        "https://github.com/harpreetsahota204/mistral_embed_voxel51"
    )
    model = foz.load_zoo_model("mistral-multimodal-embed-1b-torch")
"""

from typing import Any

from huggingface_hub import snapshot_download

# Relative, so DataLoader workers resolve the module the same way the parent
# process did (the zoo imports this package by path, not by name)
from .zoo import REPO_ID, REVISION, MistralEmbedModel, MistralEmbedModelConfig


def download_model(model_name: str, model_path: str) -> None:
    """Downloads the checkpoint, including its remote code, at the pinned
    revision.

    Pinned because ``trust_remote_code`` executes the repo's Python: the code
    that runs must be the code that was reviewed, not whatever is pushed
    later. Files already in ``model_path`` are not downloaded again.

    Args:
        model_name: the manifest's ``base_name``
        model_path: the directory to download into
    """
    snapshot_download(repo_id=REPO_ID, revision=REVISION, local_dir=model_path)


def load_model(
    model_name: str | None = None,
    model_path: str | None = None,
    **kwargs: Any,
) -> MistralEmbedModel:
    """Loads the model from ``model_path``.

    Args:
        model_name: the manifest's ``base_name``
        model_path: the directory :func:`download_model` wrote; when None, the
            pinned revision is read from the Hugging Face Hub
        **kwargs: :class:`MistralEmbedModelConfig` parameters, e.g. ``mode``,
            ``text_only``, ``video_fps``, ``max_video_frames``, ``device``

    Returns:
        a :class:`MistralEmbedModel`
    """
    config_dict = {"model_path": model_path}
    config_dict.update(kwargs)
    return MistralEmbedModel(MistralEmbedModelConfig(config_dict))
