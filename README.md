# Mistral-Multimodal-Embed-1B for FiftyOne

A [FiftyOne](https://docs.voxel51.com/) remote zoo model and a plugin for
[Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B).
The model embeds text, images and video clips into one 1024-d space, so an
index built from images or video windows can be searched with text.

- **Images:** `compute_embeddings`, similarity indexes, visualization, and
  text or image search.
- **Video, LeRobot and multimodal (MCAP) datasets:** the plugin embeds each
  time window (5 s by default) of every camera stream as one 16-frame clip,
  plots the windows and registers a similarity index.
- **Whole videos:** load with `mode="video"`.

Requires a CUDA GPU. The model refuses to load without one.

## Install the model

```python
import fiftyone.zoo as foz

foz.register_zoo_model_source(
    "https://github.com/harpreetsahota204/mistral_embed_voxel51"
)
model = foz.load_zoo_model("mistral-multimodal-embed-1b-torch")
```

`download_model` fetches the checkpoint, including its `trust_remote_code`
modeling files, pinned to revision
`bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`.

## Images and text

```python
import fiftyone.brain as fob

fob.compute_similarity(
    dataset,
    model="mistral-multimodal-embed-1b-torch",
    brain_key="mistral_sim",
)
view = dataset.sort_by_similarity(
    "a dog on a beach", brain_key="mistral_sim", k=25
)
```

Pass the zoo model **name**, not a model object. FiftyOne records the name
and reloads the model to embed text queries in the App.

## Video, LeRobot and MCAP windows

Install the plugin from [`plugin/`](plugin/), either through Settings →
Plugins in the App or with `fiftyone.management.upload_plugin("plugin")`.
Then run **Compute Mistral window embeddings** from the App as a delegated
operation on a GPU orchestrator. It runs three steps:

1. embeds each camera stream's windows (`window_method="video"`)
2. plots them under your brain key
3. registers `<brain key>_sim` for similarity search

If the dataset has no projections directory, the form also asks for an
**Output directory**: a bucket URI the GPU job can write to, such as
`gs://bucket/path`. The set lands at `<directory>/embeddings/<brain key>`.

To search windows with text, add your queries through the built-in
**Preseed text embeddings** operator.

## Model parameters

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `None` | `"video"` embeds each video whole on the per-sample path |
| `video_fps` | `4.0` | frames per second decoded from each window |
| `max_video_frames` | `16` | frames per clip, spread evenly, keeping the first and last |
| `text_only` | `False` | embed prompts only; media methods raise |

## Tests

These need a CUDA GPU and download the checkpoint (about 2.5 GB) once:

```bash
python -m pytest tests -q
```

The parity tests check image–text and video–text similarities against the
values published on the model card, within 0.005.

## License

The code in this repo is Apache-2.0. The model is Apache-2.0
([model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)).
