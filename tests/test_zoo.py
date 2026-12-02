"""GPU tests for the Mistral-Multimodal-Embed-1B remote zoo source.

The parity tests compare against the similarities published on the model
card, so a pass means the vectors are right, not merely shaped right. Every
test needs a CUDA GPU and the model checkpoint (about 2.5 GB, downloaded once
into ``tests/.assets`` at the pinned revision by the source's own
``download_model``).

Run from the repo root::

    .venv/bin/python -m pytest tests -q
"""

import importlib
import json
import os
import shutil
import sys
import urllib.request

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Imported as a package, the way the zoo imports a remote source
sys.path.insert(0, os.path.dirname(REPO_DIR))
source = importlib.import_module(os.path.basename(REPO_DIR))
zoo = importlib.import_module(os.path.basename(REPO_DIR) + ".zoo")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on CUDA only"
)

ASSETS_URL = (
    "https://raw.githubusercontent.com/mistralai/mistral-multimodal-embed/"
    "main/assets"
)
ASSETS_DIR = os.path.join(REPO_DIR, "tests", ".assets")

TEXTS = ["iconic windmill", "a gothic cathedral", "a statue in a sunny square"]

#: Published on the model card; rows are image_00, image_01 (or the video),
#: columns are TEXTS
CARD_IMAGE_TEXT = np.array(
    [[0.1953, 0.1275, 0.1447], [0.1071, 0.2144, 0.1063]]
)
CARD_VIDEO_TEXT = np.array([[0.1495, 0.1446, 0.3000]])

#: bfloat16 on GPU vs the card's reference run; measured max diff 0.004
TOLERANCE = 0.005

ZOO_NAME = "mistral-multimodal-embed-1b-torch"


def _asset(name: str) -> str:
    """The local path of a model-card asset, downloading it once."""
    os.makedirs(ASSETS_DIR, exist_ok=True)
    path = os.path.join(ASSETS_DIR, os.path.basename(name))
    if not os.path.isfile(path):
        urllib.request.urlretrieve(f"{ASSETS_URL}/{name}", path)

    return path


def _card_frames(path: str, num_frames: int = 16) -> list[Image.Image]:
    """16 evenly spaced RGB frames, decoded exactly as the model card does."""
    capture = cv2.VideoCapture(path)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in (
        np.linspace(0, frame_count - 1, num_frames).round().astype(int)
    ):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = capture.read()
        assert ok, f"could not decode frame {index} of {path}"
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    capture.release()
    return frames


def _all_frames(path: str) -> list[np.ndarray]:
    """Every RGB frame of a video, in order."""
    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    capture.release()
    return frames


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture(scope="module")
def checkpoint_dir() -> str:
    """The pinned checkpoint, written by the source's own download_model.

    Not the Hugging Face cache's snapshot directory: its files are symlinks
    into ``blobs/``, and transformers 5.10.2 resolves the remote code's
    relative imports beside the symlink TARGET, where they do not exist.
    The zoo always loads from a download_model directory, so this is the
    layout to test.
    """
    path = os.path.join(ASSETS_DIR, "mistral-multimodal-embed-1b")
    source.download_model(ZOO_NAME, path)
    return path


@pytest.fixture(scope="module")
def model(checkpoint_dir):
    return source.load_model(ZOO_NAME, checkpoint_dir)


@pytest.fixture(scope="module")
def text_features(model) -> np.ndarray:
    return model.embed_prompts(TEXTS)


def test_contract(model):
    """The attributes FiftyOne's zoo, brain and window engine read."""
    assert model.has_embeddings
    assert model.can_embed_prompts
    assert model.media_type == "image"
    assert model.device.type == "cuda"
    assert model.config.video_fps == zoo.DEFAULT_VIDEO_FPS
    assert model.config.max_video_frames == zoo.DEFAULT_MAX_VIDEO_FRAMES
    assert callable(model.embed_frames)

    with pytest.raises(ValueError):
        model.mode = "audio"


def test_image_text_parity(model, text_features):
    images = [Image.open(_asset(f"images/image_0{i}.jpg")) for i in (0, 1)]
    image_features = model.embed_all(images)

    assert image_features.shape == (2, 1024)
    np.testing.assert_allclose(
        np.linalg.norm(image_features, axis=1), 1.0, atol=1e-3
    )

    similarity = image_features @ text_features.T
    assert np.abs(similarity - CARD_IMAGE_TEXT).max() < TOLERANCE
    assert (similarity.argmax(1) == CARD_IMAGE_TEXT.argmax(1)).all()


def test_image_inputs_agree(model):
    """PIL, HWC array and CHW tensor inputs embed identically, since the
    DataLoader and direct callers hand over different types."""
    pil = Image.open(_asset("images/image_00.jpg")).convert("RGB")
    # A copy: a PIL buffer is read-only, which torch.from_numpy warns about
    array = np.array(pil)
    tensor = torch.from_numpy(array).permute(2, 0, 1).cuda()

    vectors = model.embed_all([pil, array, tensor])
    assert _cosine(vectors[0], vectors[1]) > 0.9999
    assert _cosine(vectors[0], vectors[2]) > 0.9999


def test_video_text_parity(model, text_features):
    clip = model.embed_frames(_card_frames(_asset("videos/video_02.mp4")))

    assert clip.shape == (1024,)
    similarity = clip[None, :] @ text_features.T
    assert np.abs(similarity - CARD_VIDEO_TEXT).max() < TOLERANCE
    assert similarity.argmax() == CARD_VIDEO_TEXT.argmax()


def test_embed_frames_takes_engine_tensor(model):
    """The window engine hands over a (T, 3, H, W) uint8 tensor on the
    device, often with more frames than a clip holds; it must embed the
    same evenly spaced frames the card would."""
    frames = _all_frames(_asset("videos/video_02.mp4"))
    assert len(frames) > zoo.DEFAULT_MAX_VIDEO_FRAMES

    engine_tensor = (
        torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).cuda()
    )
    from_tensor = model.embed_frames(engine_tensor, fps=30.0, subsample=False)

    keep = zoo._evenly_spaced(len(frames), zoo.DEFAULT_MAX_VIDEO_FRAMES)
    from_pils = model.embed_frames([Image.fromarray(frames[i]) for i in keep])

    assert _cosine(from_tensor, from_pils) > 0.9999


def test_whole_video_matches_card(model, text_features):
    """embed() on an open FFmpegVideoReader, the per-sample video path."""
    import eta.core.video as etav

    with etav.FFmpegVideoReader(_asset("videos/video_02.mp4")) as reader:
        clip = model.embed(reader)

    similarity = clip[None, :] @ text_features.T
    assert np.abs(similarity - CARD_VIDEO_TEXT).max() < TOLERANCE


def test_prompt_batch_matches_single(model, text_features):
    """Padding a batch must not move any prompt's vector."""
    for text, batched in zip(TEXTS, text_features, strict=True):
        assert _cosine(model.embed_prompt(text), batched) > 0.999


def test_text_only_refuses_media(model):
    model.config.text_only = True
    try:
        assert not model.has_embeddings
        assert model.can_embed_prompts
        with pytest.raises(ValueError, match="text_only"):
            model.embed_all([Image.new("RGB", (64, 64))])
        with pytest.raises(ValueError, match="text_only"):
            model.embed_frames([Image.new("RGB", (64, 64))])
    finally:
        model.config.text_only = False


def test_refuses_non_cuda_device():
    config = zoo.MistralEmbedModelConfig({"device": "cpu"})
    with pytest.raises(RuntimeError, match="CUDA"):
        zoo.MistralEmbedModel(config)


def test_manifest_leaves_the_gpu_check_to_the_model():
    """No ``cpu.support: false``: eta enforces it with ``lspci``, which the
    Enterprise images lack, so it refused to load on an A100 pod. The model
    itself refuses a non-CUDA device (see test_refuses_non_cuda_device)."""
    with open(os.path.join(REPO_DIR, "manifest.json")) as f:
        (entry,) = json.load(f)["models"]

    assert "cpu" not in entry["requirements"]


def test_evenly_spaced():
    assert zoo._evenly_spaced(5, 16) == [0, 1, 2, 3, 4]
    picked = zoo._evenly_spaced(100, 16)
    assert len(picked) == 16 and picked[0] == 0 and picked[-1] == 99


def test_loads_through_the_zoo(checkpoint_dir, tmp_path, monkeypatch):
    """The real remote-zoo path: manifest discovery in model_zoo_dir, the
    module import by file path, download_model, and load_model with the
    model's directory. The checkpoint directory is linked so the download
    finds every file already present."""
    import fiftyone as fo
    import fiftyone.zoo as foz

    source_dir = tmp_path / "mistral-multimodal-embed"
    source_dir.mkdir()
    for name in ("manifest.json", "__init__.py", "zoo.py"):
        shutil.copy(os.path.join(REPO_DIR, name), source_dir / name)

    (source_dir / "mistral-multimodal-embed-1b").symlink_to(checkpoint_dir)
    monkeypatch.setattr(fo.config, "model_zoo_dir", str(tmp_path))

    assert ZOO_NAME in foz.list_zoo_models(tags="video-embeddings")
    assert ZOO_NAME in foz.list_zoo_models(tags="text-embeddings")

    loaded = foz.load_zoo_model(ZOO_NAME, mode="video")
    assert loaded.media_type == "video"
    assert loaded.embed_prompt("a windmill").shape == (1024,)
