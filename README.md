# HandSegNet

HandSegNet is a **SAM ViT-B fine-tune specialized in segmenting hands on
anime-style illustrations**. It exists because generic SAM
(`sam_vit_b_01ec64.pth`), when prompted with a rough hand region, is
unreliable on stylized/anime art — flat shading, gloves, overlapping
fingers, and non-photoreal proportions confuse it in ways it isn't confused
on photos. HandSegNet fine-tunes only SAM's mask decoder on a small
hand-annotated anime dataset to fix that, while keeping the rest of SAM
(image encoder, prompt encoder) frozen and untouched.

It was built as a component of a personal anime image/video generation
pipeline ([Ov3rLoRd](https://github.com/g915tlk-design/OVERLORD), *Onibaku
Gumi*), to drive targeted inpainting of hands without disturbing the rest
of a frame — but the model itself is a plain SAM checkpoint with no
pipeline-specific code baked in, and works standalone for anyone who needs
hand masks on anime-style images (dataset curation, cutout tools, your own
inpainting pipeline, etc.). Sibling model: [FootSegNet](https://huggingface.co/Ov3rLoRd-MLEngineer/footsegnet)
(feet/shoes, same architecture and training recipe, released earlier from
the same pipeline).

Model weights: [huggingface.co/Ov3rLoRd-MLEngineer/handsegnet](https://huggingface.co/Ov3rLoRd-MLEngineer/handsegnet)

This repository contains only the standalone inference and checkpoint
conversion scripts — it is intentionally decoupled from the private
Ov3rLoRd pipeline (no shared config, no pipeline-specific imports).

## Results — read this before trusting the headline number

| | |
|---|---|
| Base model | SAM ViT-B (`sam_vit_b_01ec64.pth`, Meta) |
| Training data | 320 hand-annotated anime images (1024×1280, fabricatedXL renders), pixel-perfect masks drawn with a stylus/mouse over a SAM pre-fill |
| Augmentation | horizontal flip × ±15° rotation → 1728 train samples from 288 base images (32 held out for validation, unaugmented) |
| Trainable parameters | mask decoder only, ~4.1M of the model's 93.7M total (image encoder + prompt encoder frozen) |
| Validation IoU (ground-truth box) | **0.8876** |
| Validation IoU (automatic box, real pipeline) | **0.722 mean / 0.773 median** (min 0.083) |
| Checkpoint size | 375 MB (`.pth`) / 375 MB (`.safetensors`, lossless conversion) |

**These are two different numbers measuring two different things:**

- **0.8876** is measured with the mask decoder prompted using the
  **ground-truth hand bounding box** (+ small random jitter) — "if you
  already know exactly where the hand is, how good is the segmentation."
  This isolates mask_decoder quality.
- **0.722 mean / 0.773 median** is measured with boxes produced by an
  **automatic upstream detector** (VLM grounding, asked to locate "the
  character's hands") instead of ground truth — closer to what you'd
  actually get running this model end-to-end without hand-supplying boxes
  yourself. Measured over the same 32-image validation set.

Unlike feet (reliably boxed from ankle keypoints via pose estimation),
**hands don't have an equally reliable off-the-shelf box source** in the
pipeline this model was built in — no dedicated hand-pose detector was
available, so an open-vocabulary VLM grounding call was used instead, and
it is noticeably less reliable on scenes with two hands (missing one hand
entirely, or placing the box on a wristband/sleeve instead of the fingers,
happened repeatedly in the 32-image check). If you supply your own
well-localized per-hand boxes (manual annotation, a detector trained on
your domain, a hand-pose model), expect results closer to the 0.8876
number than the 0.722 one.

## Setup

```bash
pip install -r requirements.txt
# torch/torchvision from https://pytorch.org/get-started/locally/ first
# (CUDA build recommended) if requirements.txt doesn't already pull a
# suitable one for your platform.
```

Download a checkpoint (`.pth` or `.safetensors`, both work) from the
[HuggingFace model repo](https://huggingface.co/Ov3rLoRd-MLEngineer/handsegnet).

## Usage

```bash
python standalone_infer.py --image examples/sample.png --checkpoint handsegnet_vit_b_best.safetensors \
    --box 345,602,399,605 --output examples/sample_handmask.png
```

`--box` is `x,y,w,h` in pixels around ONE hand. Omitting it segments the
whole image, which is **not** what you want for this model (see
[Limitations](#limitations)) — the example above uses the real
ground-truth box for `examples/sample.png` from HandSegNet's own
validation set, as a sanity-check reference.

**Two hands in frame → two calls.** This model prompts SAM with a single
box per call, same as the underlying architecture. For a scene with both
hands visible, run inference once per hand box and union the two output
masks (`np.maximum(mask1, mask2)`) yourself — there is no built-in
multi-instance mode in this checkpoint.

Output convention: **white (255) = hand, black (0) = background** (standard
segmentation convention).

### Converting to safetensors

`convert_to_safetensors.py` does a lossless conversion of the original
`.pth` state dict (verified tensor-for-tensor identical after round-trip —
no quantization, no precision loss):

```bash
python convert_to_safetensors.py --input handsegnet_vit_b_best.pth --output handsegnet_vit_b_best.safetensors --verify
```

## Limitations

**This model needs a bounding box around each hand — it is not a
full-image detector, and it is not multi-instance.** SAM is a promptable
segmenter, not a classifier: if you run it with a box covering the whole
image, it will segment whatever prominent subject best fits that box
(typically the entire character silhouette), not just a hand. You need an
upstream step (pose estimation, an object/hand detector, manual
annotation) to produce a box per hand first — see the Results section
above for how much this upstream step matters for hands specifically
(0.888 with a good box vs. 0.722 mean with an imperfect automatic one).

Beyond the box-dependency itself, three recurring failure patterns were
identified during evaluation, specific to hand anatomy (not shared with
FootSegNet, whose defects are milder: soft/"melted" edges, small
over-segmentation — a simpler shape has fewer ways to go wrong):

| Pattern | What happens | When it shows up |
|---|---|---|
| Mirroring collapse | The two hands fuse into one symmetric decorative blob instead of two anatomically distinct hands — no individual fingers or thumbs delineated | Compositions where both hands touch or interlock (praying/cupping gestures, hands clasped together, especially when also holding an object) |
| Finger dropout | One or more individual fingers are missing or truncated in the predicted mask even though the box is correctly placed | Splayed/spread-fingers poses where fingers are clearly separated (not touching) — a different failure mode from mirroring, not caused by finger contact |
| Box misses a hand entirely | Upstream box detector (whatever you use) places the box on the wrong region (wrist, sleeve, accessory) or only finds one of two hands in frame | Two-hand compositions, hands partially occluded by an interaction (typing, holding an object), hands close together |

The first two are limits of the current training data/model itself and are
not expected to be fixed by more pipeline engineering. The third is a
property of whatever upstream box source you use, not of this checkpoint —
but it dominates real end-to-end error more than the first two combined in
the evaluation behind the 0.722 number above, so don't skip investing in a
good box source.

Other things to know:
- Trained exclusively on a specific anime rendering style (fabricatedXL,
  1024×1280 compositions) and not benchmarked outside that distribution —
  no claim is made about how it performs on other anime/illustration
  styles, and it is likely to degrade further on styles further from that
  distribution (chibi, western cartoon, photo).
- Validation set is small (32 images) and drawn from the same generation
  pipeline as training data, not an independent held-out distribution —
  treat both IoU numbers above as in-distribution estimates, not a
  general-purpose benchmark.
- Two known-bad training images (fully collapsed into the mirroring
  pattern above) were identified and excluded from both train and
  validation sets rather than "fixed" — the pattern itself remains present
  in the model's behavior on similar new inputs, exclusion only kept
  unrecoverable examples out of the training signal.

## License

The code in this repository (inference and conversion scripts) is licensed
under **MIT** — see [LICENSE](LICENSE).

The published model weights on
[HuggingFace](https://huggingface.co/Ov3rLoRd-MLEngineer/handsegnet) are
licensed separately under **Apache 2.0** (the patent clause is relevant
for a reusable downstream model) — see the model card there for details.

## Support this project

If HandSegNet is useful to you, consider supporting further development:
[Ko-fi](https://ko-fi.com/ov3rlord)

## Acknowledgements

Built on [Segment Anything](https://github.com/facebookresearch/segment-anything)
(Meta AI, Apache 2.0). Part of the [Ov3rLoRd](https://github.com/g915tlk-design/OVERLORD)
pipeline (Onibaku Gumi).
