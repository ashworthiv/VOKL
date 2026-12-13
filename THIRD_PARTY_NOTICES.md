# Third-party notices

VOKL's own source code (the Rust app in `src/`, the scripts in `scripts/`, and the original parts of `engine/rvc-fast`) is MIT-licensed; see `LICENSE`.

This file lists third-party code that is **included** in this repository, software that VOKL **installs or runs** but does not include, and the **model weights** that `scripts/setup.sh` and the tools download. Nothing in the last two groups is redistributed by VOKL; each is fetched from its original source and is governed by its own terms. Where a license could not be determined it is marked **unknown**; check the source yourself before using output commercially.

This is a good-faith summary, not legal advice.

## Code included in this repository

| Component | Where | Origin | License |
|---|---|---|---|
| RVC ONNX synthesizer (`models_onnx.py`, `attentions.py`, `commons.py`, `modules.py`, `transforms.py`) | `engine/rvc-fast/rvc_fast/vendor/rvc_project/` | [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), tag `2.1.230814` (commit `4cf1ad4`). Imports rewritten, otherwise unmodified. | MIT, Copyright (c) 2023 liujing04, 源文雨 (`vendor/rvc_project/LICENSE`) |
| RMVPE network and mel front-end | `engine/rvc-fast/rvc_fast/rmvpe_model.py` | Adapted from [Applio](https://github.com/IAHispano/Applio) `rvc/lib/predictors/RMVPE.py` at commit [`11d13950`](https://github.com/IAHispano/Applio/blob/11d139508d615a6db4d48b76634a443c66170dda/rvc/lib/predictors/RMVPE.py) (2025-01-30), itself derived from RVC-Project `infer/lib/rmvpe.py`; architecture from [RMVPE](https://github.com/Dream-High/RMVPE) | MIT (Applio, Copyright (c) 2025 AI Hispano), MIT (RVC-Project, Copyright (c) 2023 liujing04, 源文雨, Ftps), Apache-2.0 (RMVPE) |
| RMVPE loading / decoding helpers, cents mapping | parts of `engine/rvc-fast/rvc_fast/f0_extract.py` (marked in the file header) | Applio / RVC-Project as above; cents constant from [CREPE](https://github.com/marl/crepe) | MIT; MIT (CREPE, Copyright (c) 2018 Jong Wook Kim) |

Full license texts: `engine/rvc-fast/LICENSES/` (`RVC-Project-MIT.txt`, `Applio-MIT.txt`, `RMVPE-Apache-2.0.txt`, `CREPE-MIT.txt`).

**Provenance note.** The RMVPE code above derives from Applio's `RMVPE.py`, which is byte-identical at Applio commit `11d13950` (2025-01-30, MIT, "Copyright (c) 2025 AI Hispano") to the copy shipped in rvc-cli (CC BY-NC 4.0). Applio has been MIT since 2024-05-24 (commit `272d81d9`), and all Applio-specific changes to that file postdate the switch; the underlying code is also MIT in RVC-Project. VOKL relies on the MIT grants and credits them; no code in this repository is derived *only* from CC BY-NC sources.

## Software VOKL installs or runs (not included)

| Component | Installed by | Used for | License |
|---|---|---|---|
| [ffmpeg](https://ffmpeg.org) | Homebrew (`setup.sh`) or you | Decoding, mixing, MP3 export, waveforms | LGPL-2.1+ / GPL-2+ depending on build (Homebrew's build is GPL) |
| [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 0.41.0 | `setup.sh` (pip) | Stem separation | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | `setup.sh` (pip, rvc-fast dependency) | Inference | MIT |
| [PyTorch](https://pytorch.org), librosa, NumPy, SciPy, faiss-cpu, soundfile, typer, rich, onnx | `setup.sh` (pip) | rvc-fast / audio-separator dependencies | BSD-style / MIT / ISC (see each package) |
| [rvc-cli](https://github.com/blaisewf/rvc-cli) (optional, `--with-rvc-cli`), commit `e57f1e7` | `setup.sh` (git clone) | Optional PyTorch conversion engine | **CC BY-NC 4.0: non-commercial use only.** Not distributed with VOKL; `setup.sh` asks you to accept the license before cloning it. Unmaintained upstream. |

## Model weights (downloaded, never committed)

| Model | Used for | Source | License |
|---|---|---|---|
| `rmvpe.onnx`<br>sha256 `5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd` | Pitch extraction (rvc-fast) | [huggingface.co/lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) | Repo tagged MIT (Copyright (c) 2022 lj1995), **with an added clause: "This software is for research use only; users of the software and those who distribute sounds exported by it bear full responsibility. If you do not accept this, you may not use or reference any code or files in the package."** (translated from Chinese). Original RMVPE model: Apache-2.0 code; weight license unknown. |
| `vec-768-layer-12.onnx`<br>sha256 `b3886e7dff1495cda514f94f4680a7b1261e05d6929f5c764cdb17934b413c2a` | Content features (rvc-fast) | [huggingface.co/NaruseMioShirakana/MoeSS-SUBModel](https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel) | Hosting repo tagged **GPL-3.0**. It is an ONNX export of [ContentVec](https://github.com/auspicious3000/contentvec) (MIT). The license of this specific export is effectively GPL-3.0-or-unknown. |
| `hubert_base.pt` (only via `rvc-fast download hubert`) | Not used by default | lj1995/VoiceConversionWebUI | Same as `rmvpe.onnx` |
| `model_bs_roformer_ep_317_sdr_12.9755.ckpt` | Vocal / instrumental (Best) | Downloaded by audio-separator from [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo) releases (by viperx) | **Unknown** |
| `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` | Lead / backing vocals | Same (by aufr33 & viperx) | **Unknown** |
| `UVR-MDX-NET-Inst_HQ_3.onnx` | Vocal / instrumental (Fast) | Same ([Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) models) | **Unknown** (the UVR app is MIT; the weights have no stated license) |
| rvc-cli prerequisites (RMVPE, ContentVec, etc.) | Optional engine only | Downloaded by rvc-cli from its own sources | See rvc-cli; **unknown** per file |
| Your voice model (`.pth` / `.onnx` / `.index`) | Voice conversion | You | Yours. Only use voices you have the right to use. |

## Rust crates (statically linked into the app)

Direct dependencies (from `Cargo.toml`):

| Crate | License |
|---|---|
| [eframe / egui](https://github.com/emilk/egui) 0.29 | MIT OR Apache-2.0 |
| [rodio](https://github.com/RustAudio/rodio) 0.19 (with [Symphonia](https://github.com/pdeljanov/Symphonia) decoders) | MIT OR Apache-2.0 (rodio); **MPL-2.0** (Symphonia) |
| [rfd](https://github.com/PolyMeilex/rfd) 0.15 | MIT |
| [serde](https://serde.rs) 1, serde_json 1 | MIT OR Apache-2.0 |
| [dirs](https://github.com/dirs-dev/dirs-rs) 5 | MIT OR Apache-2.0 |

### Fonts embedded in the app (egui's defaults, via `epaint_default_fonts`)

| Font | License | Text |
|---|---|---|
| Ubuntu Light | Ubuntu Font Licence 1.0 | `LICENSES/egui-fonts/Ubuntu-Font-Licence-1.0.txt` |
| Hack Regular | MIT (Hack), Bitstream Vera License (Bitstream Vera Sans Mono), public domain (DejaVu changes) | `LICENSES/egui-fonts/Hack-License.txt` |
| Noto Emoji Regular | SIL Open Font License 1.1 | `LICENSES/egui-fonts/NotoEmoji-OFL-1.1.txt` |
| emoji-icon-font | MIT, Copyright (c) 2014 John Slegers | `LICENSES/egui-fonts/emoji-icon-font-MIT.txt` |

`scripts/bundle.sh` copies these texts, `LICENSE` and this file into `VOKL.app/Contents/Resources/`.

The full macOS dependency graph (`cargo tree --target aarch64-apple-darwin -e normal`, 150 crates) is MIT / Apache-2.0 for the most part, plus Unicode-3.0 (ICU data), Zlib, BSD-2-Clause / BSD-3-Clause, ISC, 0BSD and Unlicense (all dual- or multi-licensed with MIT/Apache), the font licences above, and **MPL-2.0** for Symphonia (`symphonia*`) and `option-ext`. There are no GPL or LGPL crates. The MPL-2.0 sources are available unmodified from their repositories and crates.io. Re-run that `cargo tree` command and check each crate's `license` field for the complete, current list.
