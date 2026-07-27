# degraded-frame-retrieval

**Text-to-image retrieval that knows when a frame is too degraded to trust.**

Search a pile of CCTV or dashcam frames with a sentence ("a person in a dark jacket near the gate") and the usual answer is a CLIP-style model ranking every frame by similarity. That breaks down on real camera footage: motion blur, low light, compression blocks and tiny far-away subjects all produce embeddings the model is confidently wrong about. A blurry frame can outrank a sharp one simply because it is vague enough to match anything.

This project builds a retrieval layer on top of frozen vision-language encoders that:

1. **estimates how reliable each crop of a frame is** before trusting its embedding,
2. **aggregates crop scores weighted by that reliability**, so a sharp crop of the subject counts for more than a smeared background, and
3. **normalizes scores across sources** (different cameras, resolutions and encoders) so results from a good camera and a bad camera can be ranked together.

No encoder is fine-tuned. Everything works on top of off-the-shelf CLIP and SigLIP weights.

---

## Status

This is an early-stage research codebase. Be clear about what exists today:

| Component | State |
|---|---|
| Encoder interface (`ImageTextEncoder`) with a shared contract for CLIP and SigLIP | **Done**, tested |
| CLIP ViT-B/16 (LAION-2B) and SigLIP ViT-B/16 (WebLI) wrappers via `open_clip` | **Done** |
| Pre-projection feature norms exposed per image (the first reliability signal) | **Done**, tested |
| Deterministic mock encoder so the test suite runs in CI with no model weights | **Done** |
| Strict lint, type-check, test and repository-hygiene CI | **Done**, green |
| Crop-level reliability estimation (blur, noise, compression, size cues) | Planned |
| Reliability-weighted score aggregation | Planned |
| Cross-source score normalization | Planned |
| Evaluation on degraded-retrieval benchmarks | Planned |
| `dfr` CLI subcommands | Scaffolded (`dfr --version` only) |

---

## Why feature norms

Both encoders return two things for every image:

- `joint_space_embeddings`: the usual L2-normalized vector used to score against a caption, and
- `pre_projection_feature_norms`: the magnitude of the visual features *before* they are projected into the shared image-text space.

The final normalization throws magnitude away, but magnitude carries information. In recognition models, low feature norm is a well-known proxy for an input the network finds hard to recognise (for example, blurred or tiny faces). Keeping it, instead of discarding it at the projection step, gives the reliability estimator a signal that comes from the encoder itself rather than only from hand-crafted image-quality metrics.

For CLIP, this is done by temporarily detaching the visual projection so the tower returns pre-projection features, then reapplying the same projection. A test checks that the result matches CLIP's own `encode_image` output, so the split does not change the embedding.

---

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/KarthikGovindan320/degraded-frame-retrieval.git
cd degraded-frame-retrieval
uv sync
uv run pytest -m "not requires_model_weights"
```

PyTorch is installed from the CPU wheel index by default, so no GPU is needed to run the tests.

### Score images against captions

```python
from PIL import Image
from dfr.encoders import ClipEncoder

encoder = ClipEncoder()  # downloads ViT-B-16 / laion2b_s34b_b88k on first use

frames = [Image.open("frame_001.jpg"), Image.open("frame_002.jpg")]
captions = ["a person in a dark jacket", "an empty corridor"]

encoding = encoder.encode_images_with_feature_norms(frames)
similarity = encoding.joint_space_embeddings @ encoder.encode_texts(captions).T

print(similarity)                          # frames x captions
print(encoding.pre_projection_feature_norms)  # one reliability signal per frame
```

`SigLipEncoder` is a drop-in replacement with the same interface.

---

## Project layout

```text
src/dfr/
  encoders/
    base.py                ImageTextEncoder contract, ImageEncoding, l2_normalize
    clip_encoder.py        CLIP wrapper that exposes pre-projection features
    siglip_encoder.py      SigLIP wrapper (trunk / head split)
    open_clip_runtime.py   model loading, preprocessing, text encoding
  cli.py                   `dfr` entry point
  types.py                 shared array type aliases
tests/
  mock_encoder.py          deterministic encoder used in CI
  synthetic_imagery.py     solid, checkerboard, gradient and noise test images
  test_encoders.py         encoder contract tests (+ two that need real weights)
  test_repository_hooks.py tests for the repository's own hygiene hooks
scripts/                   hygiene hooks run by pre-commit and CI
```

---

## Engineering

- **Type-checked:** `mypy --strict` over `src`, `tests` and `scripts`.
- **Linted and formatted:** `ruff` with a broad rule set (bugbear, pyupgrade, annotations, pathlib, simplify and more).
- **Tested without weights:** a deterministic mock encoder implements the same interface, so the contract tests run in CI in seconds. Tests that need real CLIP weights are marked `requires_model_weights` and run locally with `uv run pytest`.
- **Reproducible:** dependencies are locked in `uv.lock`, and CI runs with `UV_FROZEN=1`.
- **Hygiene checks:** pre-commit and CI reject committed secrets, model weights, array dumps, notebooks and imagery, so the repository stays small and reviewable.
- **Self-describing code:** the codebase avoids comments and docstrings, and a hook enforces this. Names and tests carry the explanation instead.

Run the full local check:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

---

## Roadmap

1. Crop proposals over each frame and per-crop quality features (blur via wavelet energy, noise, blockiness, subject size), combined with encoder feature norms into a reliability score.
2. Reliability-weighted aggregation of crop-to-caption scores into a frame score.
3. Per-source score normalization so rankings stay comparable across cameras and encoders.
4. An evaluation harness on synthetically degraded retrieval sets, reporting recall@k against an unweighted baseline.
5. `dfr index` and `dfr search` CLI subcommands, then a small web demo.
