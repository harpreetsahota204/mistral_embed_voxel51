"""FiftyOne model wrapper for Mistral-Multimodal-Embed-1B.

One model embeds text, images and video clips into a shared 1024-d space, so
an index built from images or video windows answers text queries.

How FiftyOne reaches each method:

-   **Images**: ``compute_embeddings`` / brain similarity and visualization
    call :meth:`MistralEmbedModel.embed_all` (via ``TorchImageModel``'s
    ``_predict_all`` → :meth:`MistralEmbedModel._forward_pass`).
-   **Text**: similarity search and the prompt cache call
    :meth:`MistralEmbedModel.embed_prompts`.
-   **Video windows** (video, LeRobot and MCAP datasets with
    ``window_method="video"``): the multimodal window engine decodes each
    window's frames by capture time at ``config.video_fps``, capped at
    ``config.max_video_frames``, and calls
    :meth:`MistralEmbedModel.embed_frames` once per window.
-   **Whole videos** (per-sample path, ``mode="video"``):
    :meth:`MistralEmbedModel.embed` with an open ``FFmpegVideoReader``.

The model runs on CUDA only. Its preprocessing is always Mistral's own image
processor, because vectors are only comparable when they come from the same
model AND the same preprocessing.
"""

from typing import Any, Iterable, Sequence

import eta.core.video as etav
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

import fiftyone.core.models as fom
import fiftyone.utils.torch as fout

REPO_ID = "mistralai/Mistral-Multimodal-Embed-1B"

#: Pinned because the checkpoint loads with ``trust_remote_code``: this is the
#: revision whose code was reviewed and whose vectors were checked against the
#: model card
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"

#: The model encodes a clip as 16 evenly spaced frames, per the model card
DEFAULT_MAX_VIDEO_FRAMES = 16

#: Decode rate the window engine samples at. A 5 s window at 4 fps yields 20
#: candidate frames, enough for the engine to spread 16 across the window
DEFAULT_VIDEO_FPS = 4.0

#: Frame size the model card uses for video (images use the processor's 448)
VIDEO_FRAME_SIZE = 224

#: Prompts per forward pass; prompts are short, so this bounds memory, not
#: throughput
TEXT_BATCH_SIZE = 64

_MODES = (None, "image", "video")


def _check_mode(mode: str | None) -> str | None:
    """Returns ``mode`` if it is a supported media mode, else raises."""
    if mode not in _MODES:
        raise ValueError(
            "mode must be 'image', 'video' or None; got %r" % mode
        )

    return mode


class MistralEmbedModelConfig(fout.TorchImageModelConfig):
    """Configuration for :class:`MistralEmbedModel`.

    Args:
        model_path (None): a local checkpoint directory, as written by the
            zoo's ``download_model``; if None, :data:`REVISION` of
            :data:`REPO_ID` is read from the Hugging Face Hub
        mode (None): ``"image"`` or ``"video"``, the media type FiftyOne
            feeds the model on the per-sample path. ``"video"`` makes
            ``compute_embeddings`` embed each video whole. Windowed runs do
            not depend on it
        text_only (False): whether this instance only embeds prompts, as the
            prompt-preseeding operator requests. Media methods then raise
        video_fps (4.0): frames per second the window engine decodes from
            each window before spreading ``max_video_frames`` across it
        max_video_frames (16): the most frames of one clip the model sees
    """

    def __init__(self, d: dict[str, Any]) -> None:
        # Raw inputs: the model's own processor does all preprocessing
        d.setdefault("raw_inputs", True)
        super().__init__(d)

        self.model_path = self.parse_string(d, "model_path", default=None)
        self.mode = _check_mode(self.parse_string(d, "mode", default=None))

        self.text_only = self.parse_bool(d, "text_only", default=False)
        self.video_fps = self.parse_number(
            d, "video_fps", default=DEFAULT_VIDEO_FPS
        )
        self.max_video_frames = self.parse_int(
            d, "max_video_frames", default=DEFAULT_MAX_VIDEO_FRAMES
        )
        for name in ("video_fps", "max_video_frames"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    "%s must be positive; got %r" % (name, getattr(self, name))
                )


class MistralEmbedModel(fout.TorchImageModel, fom.PromptMixin):
    """Mistral-Multimodal-Embed-1B for embeddings, similarity and text
    search over images, video windows and whole videos.

    Example::

        import fiftyone.zoo as foz

        model = foz.load_zoo_model("mistral-multimodal-embed-1b-torch")
        dataset.compute_embeddings(model, embeddings_field="mistral")

    Args:
        config: a :class:`MistralEmbedModelConfig`

    Raises:
        RuntimeError: if no CUDA device is available or a non-CUDA device is
            requested
    """

    def __init__(self, config: MistralEmbedModelConfig) -> None:
        # Refused before any weights load: on CPU this model needs 8.5 GiB
        # in float32 or runs ~8x slower in bfloat16, and this deployment
        # runs it on GPU or not at all
        requested = torch.device(config.device) if config.device else None
        if requested is not None and requested.type != "cuda":
            raise RuntimeError(
                "Mistral-Multimodal-Embed-1B runs on a CUDA GPU only; got "
                "device=%r" % config.device
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Mistral-Multimodal-Embed-1B runs on a CUDA GPU only, and "
                "this process has none. Delegate the run to a GPU "
                "orchestrator"
            )

        self._tokenizer = None
        self._image_processor = None
        self._video_processor = None
        self._mode = config.mode
        super().__init__(config)

    @property
    def mode(self) -> str | None:
        """The media type FiftyOne feeds this model: ``"image"``,
        ``"video"``, or None for images."""
        return self._mode

    @mode.setter
    def mode(self, value: str | None) -> None:
        self._mode = _check_mode(value)

    @property
    def media_type(self) -> str:
        return self._mode or "image"

    @property
    def has_embeddings(self) -> bool:
        return not self.config.text_only

    @property
    def can_embed_prompts(self) -> bool:
        return True

    def _download_model(self, config: MistralEmbedModelConfig) -> None:
        # The zoo's download_model fetched the checkpoint already, or
        # _load_model reads the pinned revision from the Hub
        pass

    def _load_model(self, config: MistralEmbedModelConfig) -> torch.nn.Module:
        source = config.model_path or REPO_ID
        # A local directory IS the pinned snapshot; the Hub needs the pin
        kwargs = {} if config.model_path else {"revision": REVISION}

        model = AutoModel.from_pretrained(
            source, trust_remote_code=True, dtype=torch.bfloat16, **kwargs
        )
        model = model.eval().to(self._device)

        self._tokenizer = AutoTokenizer.from_pretrained(
            source, trust_remote_code=True, **kwargs
        )
        self._image_processor = AutoImageProcessor.from_pretrained(
            source, trust_remote_code=True, **kwargs
        )
        self._video_processor = AutoImageProcessor.from_pretrained(
            source, trust_remote_code=True, size=VIDEO_FRAME_SIZE, **kwargs
        )
        return model

    def _require_vision(self) -> None:
        """Refuses the media paths of an instance loaded for prompts."""
        if self.config.text_only:
            raise ValueError(
                "This model was loaded with text_only=True, so it only embeds "
                "prompts. Load it without text_only to embed media"
            )

    def _forward_pass(self, imgs: Sequence[Any]) -> np.ndarray:
        """Embeds a batch of images as a ``num_images x 1024`` array."""
        self._require_vision()
        pils = [_to_pil(img) for img in imgs]
        pixel_values = [
            p.to(device=self._device, dtype=torch.bfloat16)
            for p in self._image_processor(pils)["pixel_values"]
        ]
        with torch.inference_mode():
            features = self._model.get_image_features(pixel_values)

        return features.float().cpu().numpy()

    def embed(self, arg: Any) -> np.ndarray:
        """Embeds one image, or a whole video from an open
        ``eta.core.video.FFmpegVideoReader``.

        Args:
            arg: a PIL image, numpy array or torch tensor, or an entered
                ``FFmpegVideoReader``

        Returns:
            a 1D numpy array
        """
        if isinstance(arg, etav.FFmpegVideoReader):
            return self._embed_video(arg)

        return self.embed_all([arg])[0]

    def embed_all(self, args: Iterable[Any]) -> np.ndarray:
        """Embeds images.

        Args:
            args: an iterable of PIL images, numpy arrays or torch tensors

        Returns:
            a ``num_images x 1024`` numpy array
        """
        return self._predict_all(list(args))

    def embed_frames(
        self,
        frames: Any,
        fps: float | None = None,
        subsample: bool = True,
    ) -> np.ndarray:
        """Embeds an ordered set of frames as ONE clip.

        This is the window engine's entry point: one call per window. The
        model encodes a clip from a fixed number of frames rather than a
        frame rate, so ``max_video_frames`` frames are spread evenly across
        whatever is given, keeping the first and the last. ``fps`` and
        ``subsample`` are accepted for the engine's calling convention; the
        engine already chose the frames by capture time.

        Args:
            frames: a ``(T, 3, H, W)`` or ``(T, H, W, 3)`` uint8 tensor or
                array on any device, or a sequence of frames (PIL images,
                arrays or tensors), in capture order
            fps (None): unused; see above
            subsample (True): unused; see above

        Returns:
            a 1D numpy array
        """
        self._require_vision()
        frames = list(frames)
        if not frames:
            raise ValueError("Cannot embed an empty clip")

        keep = _evenly_spaced(len(frames), self.config.max_video_frames)
        return self._embed_clip([_to_pil(frames[i]) for i in keep])

    def _embed_video(self, reader: etav.FFmpegVideoReader) -> np.ndarray:
        """Embeds a whole video (or a clip's frame range) as one clip of
        evenly spaced frames, decoding only up to the last frame kept."""
        self._require_vision()
        num_frames = len(reader)
        if num_frames <= 0:
            raise ValueError(
                "No frames could be read from the video; the file may be "
                "empty or unreadable"
            )

        keep = set(_evenly_spaced(num_frames, self.config.max_video_frames))
        last = max(keep)
        frames = []
        for index, frame in enumerate(reader):
            if index in keep:
                frames.append(_to_pil(frame))
            if index >= last:
                break

        if not frames:
            raise ValueError("No frames could be decoded from the video")

        return self._embed_clip(frames)

    def _embed_clip(self, frames: list[Image.Image]) -> np.ndarray:
        """Encodes prepared frames with the temporal encoder."""
        pixel_values = self._video_processor(frames)["pixel_values"]
        clip = torch.stack(pixel_values).to(
            device=self._device, dtype=torch.bfloat16
        )
        with torch.inference_mode():
            features = self._model.get_video_features([clip])

        return features[0].float().cpu().numpy()

    def embed_prompt(self, prompt: str) -> np.ndarray:
        """Embeds one text prompt.

        Args:
            prompt: a string

        Returns:
            a 1D numpy array
        """
        return self.embed_prompts([prompt])[0]

    def embed_prompts(self, prompts: Iterable[str]) -> np.ndarray:
        """Embeds text prompts into the same space as images and clips.

        Args:
            prompts: an iterable of strings

        Returns:
            a ``num_prompts x 1024`` numpy array
        """
        prompts = list(prompts)
        if not prompts:
            raise ValueError("prompts must contain at least one string")

        embeddings = []
        for start in range(0, len(prompts), TEXT_BATCH_SIZE):
            # The tokenizer adds the BOS/EOS the model pools from, and pads
            # on the right, which the model's EOS pooling expects
            tokens = self._tokenizer(
                prompts[start : start + TEXT_BATCH_SIZE],
                padding=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                features = self._model.get_text_features(
                    tokens.input_ids.to(self._device),
                    tokens.attention_mask.to(self._device),
                )

            embeddings.append(features.float().cpu().numpy())

        return np.vstack(embeddings)


def _evenly_spaced(num_frames: int, max_frames: int) -> list[int]:
    """Indices of at most ``max_frames`` frames spread evenly over
    ``num_frames``, keeping the first and the last, as the model card
    samples a clip."""
    if num_frames <= max_frames:
        return list(range(num_frames))

    indices = np.linspace(0, num_frames - 1, max_frames).round().astype(int)
    return sorted(set(indices.tolist()))


def _to_pil(img: Any) -> Image.Image:
    """An RGB PIL image from a PIL image, a numpy array, or a torch tensor in
    ``CHW`` or ``HWC`` layout on any device.

    PIL is the processor's reference input: for uint8 data it is
    pixel-identical to the processor's own tensor path.
    """
    if isinstance(img, Image.Image):
        return img.convert("RGB")

    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()

    img = np.asarray(img)
    channels = (1, 3, 4)
    channels_first = (
        img.ndim == 3
        and img.shape[0] in channels
        and img.shape[2] not in channels
    )
    if channels_first:
        img = np.transpose(img, (1, 2, 0))

    if np.issubdtype(img.dtype, np.floating):
        # Floats in [0, 1] are the common decoded convention; 0-255 floats
        # pass through unscaled
        if img.max() <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]

    return Image.fromarray(img).convert("RGB")
