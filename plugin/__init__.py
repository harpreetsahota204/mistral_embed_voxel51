"""Mistral-Multimodal-Embed-1B window embeddings for FiftyOne Enterprise.

The built-in multimodal forms embed a time window as ONE video clip only for
models named ``qwen*``; every other model is offered per-frame aggregation.
This operator runs the same pipeline the built-in form runs
(``compute_set_visualization`` in the built-in ``@voxel51/operators``
plugin), with ``window_method="video"``, for the remote zoo model
``mistral-multimodal-embed-1b-torch``:

1.  embed each camera stream's windows into a Parquet set
2.  reduce the set to a plot under the run's brain key
3.  register ``<brain key>_sim`` so the set answers similarity search

Search with text afterwards by adding queries through the built-in
"Preseed text embeddings" operator.
"""

import logging
from typing import Any

import fiftyone.core.collections as foc
import fiftyone.operators as foo
import fiftyone.operators.types as types
from fiftyone.multimodal.embeddings.compute import (
    compute_embeddings,
    tracked_embeddings_root,
)
from fiftyone.multimodal.embeddings.config import (
    StreamRequest,
    list_dataset_streams,
)
from fiftyone.multimodal.embeddings.similarity import (
    register_similarity_index,
)
from fiftyone.multimodal.embeddings.visualize import (
    TooFewPointsError,
    visualize_set,
)
from fiftyone.multimodal.stream_kinds import StreamKind

logger = logging.getLogger(__name__)

#: The remote zoo model this plugin runs; registered from
#: https://github.com/harpreetsahota204/mistral_embed_voxel51
MODEL_NAME = "mistral-multimodal-embed-1b-torch"

#: Qwen3-VL's default window, so the two models' sets are comparable
DEFAULT_WINDOW_SECONDS = 5.0

#: The suffix the built-in operators register a windowed plot's set under
#: for search (``SET_INDEX_SUFFIX`` in ``@voxel51/operators``), so this run's
#: plot and index pair up the same way
INDEX_SUFFIX = "_sim"

#: Streams a clip model can embed: cameras, as the built-in form defaults to
CAMERA_KINDS = frozenset((StreamKind.IMAGE.value, StreamKind.VIDEO.value))


def embed_windows(
    samples: foc.SampleCollection,
    brain_key: str,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    embeddings_dir: str | None = None,
    progress: bool | None = None,
) -> dict[str, Any]:
    """Embeds every camera stream's windows as clips, plots the set, and
    registers its similarity index.

    Resumable: rerunning with the same ``brain_key`` embeds only the
    episodes the set lacks, then re-plots.

    Args:
        samples: a video or multimodal
            :class:`fiftyone.core.collections.SampleCollection`
        brain_key: the key of the set and its plot; the index is registered
            under ``brain_key + "_sim"``
        window_seconds (5.0): the length of each window, in seconds
        embeddings_dir (None): the bucket directory the set is written
            under, at ``<embeddings_dir>/embeddings/<brain_key>``; required
            when the dataset has no projections directory
        progress (None): whether to report progress; True in a delegated run

    Returns:
        a dict describing the run, for the operator's output

    Raises:
        ValueError: if the collection has no camera streams
    """
    streams = {
        name: StreamRequest()
        for name, info in list_dataset_streams(samples).items()
        if info.eligible and info.kind.value in CAMERA_KINDS
    }
    if not streams:
        raise ValueError(
            "This collection has no image or video streams to embed"
        )

    summary = compute_embeddings(
        samples,
        MODEL_NAME,
        embeddings_key=brain_key,
        streams=streams,
        window_seconds=window_seconds,
        # One vector per window, from a clip of the window's frames, as
        # Qwen3-VL-Embedding's runs do
        window_method="video",
        embeddings_dir=embeddings_dir,
        progress=progress,
    )
    # The set's own directory, below the one passed in
    set_dir = summary["embeddings_dir"]
    dataset = samples._dataset

    # A set too small to reduce is still indexed below, as the built-in
    # operator does, so search works even without a plot
    plot_skipped = None
    try:
        visualize_set(
            dataset,
            source=set_dir,
            brain_key=brain_key,
            method="umap",
            num_dims=2,
            overwrite=True,
            model=MODEL_NAME,
        )
    except TooFewPointsError as e:
        plot_skipped = str(e)
        logger.info("Not plotting '%s': %s", brain_key, e)

    register_similarity_index(
        dataset,
        brain_key + INDEX_SUFFIX,
        set_dir,
        model=MODEL_NAME,
    )

    return {
        "complete": summary.get("complete", True),
        "episodes_done": summary.get("episodes_done"),
        "streams": sorted(streams),
        "plotted": plot_skipped is None,
        "plot_skipped": plot_skipped,
        "index_key": brain_key + INDEX_SUFFIX,
    }


def key_error(dataset: Any, brain_key: str | None) -> str | None:
    """Why ``brain_key`` cannot name a new run on ``dataset``, or None.

    Args:
        dataset: a :class:`fiftyone.core.dataset.Dataset`
        brain_key: the proposed key, or None when unset

    Returns:
        an error message, or None
    """
    if not brain_key:
        return None

    if not brain_key.isidentifier():
        return "Brain keys must be valid variable names"

    for key in (brain_key, brain_key + INDEX_SUFFIX):
        if dataset.has_brain_run(key):
            return f"Brain key '{key}' already exists"

    return None


def dir_error(embeddings_dir: str | None) -> str | None:
    """Why ``embeddings_dir`` cannot hold the set, or None.

    Args:
        embeddings_dir: the typed output directory, or None when unset

    Returns:
        an error message, or None
    """
    # A local path would be written on the GPU pod's disk, which is deleted
    # when the job ends, so only bucket URIs are accepted
    if embeddings_dir and "://" not in embeddings_dir:
        return "Enter a bucket URI, such as gs://bucket/path"

    return None


class ComputeMistralWindowEmbeddings(foo.Operator):
    """Embeds camera-stream windows with Mistral-Multimodal-Embed-1B on a
    GPU, plots them, and makes them searchable."""

    @property
    def config(self) -> foo.OperatorConfig:
        return foo.OperatorConfig(
            name="compute_mistral_window_embeddings",
            label="Compute Mistral window embeddings",
            description=(
                "Embeds each time window of a video, LeRobot or multimodal "
                "dataset's camera streams as one clip with "
                "Mistral-Multimodal-Embed-1B, plots the windows, and "
                "registers a similarity index"
            ),
            dynamic=True,
            allow_immediate_execution=False,
            allow_delegated_execution=True,
            default_choice_to_delegated=True,
        )

    def resolve_execution_options(self, ctx) -> foo.ExecutionOptions:
        # The model refuses to load without CUDA, so only GPU orchestrators
        # can run this
        return foo.ExecutionOptions(
            allow_immediate_execution=False,
            allow_delegated_execution=True,
            default_choice_to_delegated=True,
            required_compute=foo.ComputeRequirement(gpu_count=1),
        )

    def resolve_input(self, ctx) -> types.Property:
        inputs = types.Object()
        inputs.view_target(ctx)

        prop = inputs.str(
            "brain_key",
            required=True,
            label="Brain key",
            description=(
                "Names the plot; the similarity index is registered as "
                f"<brain key>{INDEX_SUFFIX}"
            ),
        )
        error = key_error(ctx.dataset, ctx.params.get("brain_key"))
        if error:
            prop.invalid = True
            prop.error_message = error

        inputs.float(
            "window_seconds",
            default=DEFAULT_WINDOW_SECONDS,
            required=True,
            label="Window length (seconds)",
            description="Each window of this length becomes one vector",
        )

        # Datasets with a projections directory write the set beside it;
        # the rest need a directory, or compute_embeddings refuses to run
        if tracked_embeddings_root(ctx.dataset) is None:
            prop = inputs.str(
                "embeddings_dir",
                required=True,
                label="Output directory",
                description=(
                    "This dataset has no projections directory, so the "
                    "embeddings need a bucket directory the GPU job can "
                    "write to. The set lands under "
                    "<directory>/embeddings/<brain key>"
                ),
                view=types.View(placeholder="e.g. gs://bucket/path"),
            )
            error = dir_error(ctx.params.get("embeddings_dir"))
            if error:
                prop.invalid = True
                prop.error_message = error

        return types.Property(
            inputs,
            view=types.View(label="Compute Mistral window embeddings"),
        )

    def execute(self, ctx) -> dict[str, Any]:
        brain_key = ctx.params["brain_key"]
        embeddings_dir = (ctx.params.get("embeddings_dir") or "").strip()
        error = key_error(ctx.dataset, brain_key) or dir_error(embeddings_dir)
        if error:
            raise ValueError(error)

        return embed_windows(
            ctx.target_view(),
            brain_key,
            window_seconds=ctx.params.get(
                "window_seconds", DEFAULT_WINDOW_SECONDS
            ),
            embeddings_dir=embeddings_dir.rstrip("/") or None,
            progress=True if ctx.delegated else None,
        )

    def resolve_output(self, ctx) -> types.Property:
        outputs = types.Object()
        outputs.list("streams", types.String(), label="Streams embedded")
        outputs.int("episodes_done", label="Episodes embedded")
        outputs.bool("plotted", label="Plotted")
        outputs.str("plot_skipped", label="Plot skipped because")
        outputs.str("index_key", label="Similarity index")

        results = ctx.results or {}
        if results and not results.get("complete", True):
            outputs.view(
                "incomplete",
                types.Warning(
                    label="The set is partial",
                    description=(
                        "Rerun with the same brain key to embed the "
                        "remaining episodes"
                    ),
                ),
            )

        return types.Property(outputs, view=types.View(label="Done"))


def register(p) -> None:
    p.register(ComputeMistralWindowEmbeddings)
