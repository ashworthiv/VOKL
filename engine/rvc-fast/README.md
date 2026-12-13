# rvc-fast

Fast RVC (Retrieval-based Voice Conversion) on Apple Silicon. Inference runs on
ONNX Runtime with the CoreML execution provider; PyTorch is only needed to
convert `.pth` voice models to ONNX.

rvc-fast is the default voice-conversion engine of [VOKL](../../README.md) and
is installed for you by `scripts/setup.sh`. You can also use it on its own.

## Install

```bash
cd engine/rvc-fast
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[convert]"
```

Requires Python 3.10+ and macOS on Apple Silicon (it also runs CPU-only elsewhere).

## Models

rvc-fast needs three files:

| File | Purpose | How to get it |
|---|---|---|
| `your-voice.onnx` | The voice | Convert your `.pth` (below). Bring your own model. |
| `rmvpe.onnx` | Pitch (F0) extraction | `rvc-fast download all` |
| `vec-768-layer-12.onnx` | ContentVec content features | `rvc-fast download all` |
| `*.index` (optional) | Feature retrieval for better likeness | Comes with your trained voice |

```bash
rvc-fast download all -o ~/.rvc-fast/models   # verified by sha256, safe to re-run
```

Where these files come from and under which terms is listed in VOKL's
`THIRD_PARTY_NOTICES.md`. The code here is MIT, but the weights are not:
the RMVPE weights are hosted with a "research use only" clause and the
ContentVec ONNX comes from a repository tagged GPL-3.0. Read those terms
before using the output commercially.

## Convert a .pth voice model to ONNX

```bash
rvc-fast convert-model my-voice.pth            # writes my-voice.onnx next to it
rvc-fast convert-model my-voice.pth -o out.onnx
rvc-fast convert-model rmvpe.pt -t rmvpe       # optional: export RMVPE yourself
```

Use the small inference `.pth` from RVC's `weights/` folder, not a
`G_*.pth` training checkpoint. Only models trained with pitch guidance
(`f0 = 1`, the norm for singing) are supported. `.pth` files are Python
pickles: only convert models from sources you trust.

## Convert a vocal

```bash
rvc-fast convert vocal.wav -o converted.wav \
  -m my-voice.onnx \
  --f0-model ~/.rvc-fast/models/rmvpe.onnx \
  --hubert   ~/.rvc-fast/models/vec-768-layer-12.onnx \
  -i my-voice.index -p 0
```

| Option | Meaning |
|---|---|
| `-p, --pitch` | Pitch shift in semitones |
| `-i, --index` / `--index-rate` | Optional retrieval index and its weight (0-1) |
| `--protect` | Consonant/breath protection as in RVC: below 0.5, unvoiced frames keep more of the original (pre-index) features; 0.5 or more turns it off. Only matters with an index. |
| `-b, --benchmark` | Print a timing breakdown |

The output is written at the voice model's own sample rate (32, 40 or 48 kHz).
The first run compiles CoreML kernels and can take 30-60 s; later runs are fast.

## Other commands

```bash
rvc-fast info                      # ONNX Runtime providers (is CoreML available?)
rvc-fast verify my-voice.onnx      # check an ONNX model and print its inputs
rvc-fast benchmark vocal.wav -m my-voice.onnx -n 3
```

## License and credits

MIT, see [LICENSE](LICENSE). Parts are derived from or vendored from:

- [RVC-Project / Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (MIT): ONNX synthesizer in `rvc_fast/vendor/rvc_project/`, RMVPE network
- [Applio](https://github.com/IAHispano/Applio) (MIT): RMVPE PyTorch implementation
- [RMVPE](https://github.com/Dream-High/RMVPE) (Apache-2.0): pitch model architecture
- [CREPE](https://github.com/marl/crepe) (MIT): pitch cents mapping

Full license texts are in [LICENSES/](LICENSES/).
