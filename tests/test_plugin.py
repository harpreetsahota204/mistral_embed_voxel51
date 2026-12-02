"""Unit tests for the window-embeddings plugin; no GPU or database needed.

The multimodal pipeline itself is FiftyOne's and runs for real in a deployment;
these pin down what the plugin asks of it: the model, the clip-per-window
method, camera streams only, and the plot and index keys paired the way the
built-in operators pair them.
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_INIT = os.path.join(REPO_DIR, "plugin", "__init__.py")


def _load_plugin():
    """Imports the plugin by file path, as FiftyOne's plugin loader does."""
    spec = importlib.util.spec_from_file_location(
        "mistral_embed_plugin", PLUGIN_INIT
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


plugin = _load_plugin()


def _stream(kind: str, eligible: bool = True) -> SimpleNamespace:
    return SimpleNamespace(eligible=eligible, kind=SimpleNamespace(value=kind))


class _FakeDataset:
    def __init__(self, brain_keys=()):
        self._brain_keys = set(brain_keys)

    def has_brain_run(self, key: str) -> bool:
        return key in self._brain_keys


@pytest.fixture
def calls(monkeypatch):
    """Records the pipeline calls the plugin makes, without running them."""
    recorded = {}

    monkeypatch.setattr(
        plugin,
        "list_dataset_streams",
        lambda samples: {
            "front_camera": _stream("video"),
            "wrist_image": _stream("image"),
            "joint_states": _stream("scalar"),
            "broken_camera": _stream("video", eligible=False),
        },
    )

    def compute(samples, model, **kwargs):
        recorded["compute"] = (model, kwargs)
        return {"embeddings_dir": "/sets/key", "episodes_done": 3}

    def visualize(dataset, **kwargs):
        recorded["visualize"] = kwargs

    def register(dataset, key, source, model=None):
        recorded["register"] = (key, source, model)

    monkeypatch.setattr(plugin, "compute_embeddings", compute)
    monkeypatch.setattr(plugin, "visualize_set", visualize)
    monkeypatch.setattr(plugin, "register_similarity_index", register)
    return recorded


def test_embeds_camera_windows_as_clips(calls):
    samples = SimpleNamespace(_dataset=_FakeDataset())
    result = plugin.embed_windows(samples, "mistral", progress=True)

    model, kwargs = calls["compute"]
    assert model == "mistral-multimodal-embed-1b-torch"
    assert kwargs["window_method"] == "video"
    assert kwargs["window_seconds"] == 5.0
    assert kwargs["embeddings_key"] == "mistral"
    assert kwargs["progress"] is True
    # No directory given: compute_embeddings uses the projections directory
    assert kwargs["embeddings_dir"] is None
    # Cameras only: no scalar streams, nothing ineligible
    assert sorted(kwargs["streams"]) == ["front_camera", "wrist_image"]

    assert calls["visualize"]["brain_key"] == "mistral"
    assert calls["visualize"]["source"] == "/sets/key"
    assert calls["register"] == (
        "mistral_sim",
        "/sets/key",
        "mistral-multimodal-embed-1b-torch",
    )

    assert result["plotted"] is True
    assert result["index_key"] == "mistral_sim"
    assert result["episodes_done"] == 3


def test_passes_the_output_directory_through(calls):
    samples = SimpleNamespace(_dataset=_FakeDataset())
    plugin.embed_windows(samples, "mistral", embeddings_dir="gs://b/sets")

    assert calls["compute"][1]["embeddings_dir"] == "gs://b/sets"


def test_dir_error():
    assert plugin.dir_error(None) is None
    assert plugin.dir_error("") is None
    assert plugin.dir_error("gs://bucket/path") is None
    # Local paths would be lost with the GPU pod
    assert "bucket URI" in plugin.dir_error("/tmp/sets")
    assert "bucket URI" in plugin.dir_error("sets")


def test_indexes_even_when_too_few_points_to_plot(calls, monkeypatch):
    def too_few(dataset, **kwargs):
        raise plugin.TooFewPointsError("need 4 points, have 2")

    monkeypatch.setattr(plugin, "visualize_set", too_few)
    samples = SimpleNamespace(_dataset=_FakeDataset())
    result = plugin.embed_windows(samples, "mistral")

    assert result["plotted"] is False
    assert "need 4 points" in result["plot_skipped"]
    assert calls["register"][0] == "mistral_sim"


def test_refuses_collections_without_cameras(calls, monkeypatch):
    monkeypatch.setattr(
        plugin,
        "list_dataset_streams",
        lambda samples: {"joint_states": _stream("scalar")},
    )
    with pytest.raises(ValueError, match="no image or video streams"):
        plugin.embed_windows(SimpleNamespace(_dataset=None), "mistral")

    assert "compute" not in calls


def test_key_error():
    dataset = _FakeDataset(brain_keys={"taken", "half_sim"})
    assert plugin.key_error(dataset, None) is None
    assert plugin.key_error(dataset, "fresh") is None
    assert "variable names" in plugin.key_error(dataset, "bad-key")
    assert "taken" in plugin.key_error(dataset, "taken")
    # The index key collides even when the plot key is free
    assert "half_sim" in plugin.key_error(dataset, "half")


def test_runs_delegated_on_a_gpu_only():
    operator = plugin.ComputeMistralWindowEmbeddings()
    assert operator.config.allow_immediate_execution is False
    assert operator.config.allow_delegated_execution is True

    options = operator.resolve_execution_options(ctx=None)
    assert options.allow_immediate_execution is False
    assert options.required_compute.gpu_count == 1
