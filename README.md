# VOKL

**AI vocals for producers, on your own Mac.** Drop in a song, pick a voice, and get back a cover: the vocal pulled out, sung by a different voice, run through a vocal chain and mixed back over the beat. One click, or step by step.

Everything runs locally. No uploads, no accounts, no credits, no queue. VOKL doesn't ship with any voices: **bring your own voice model** (an RVC `.pth` or `.onnx`) that you trained or have the rights to use.

<p align="center"><img src="assets/demo.gif" alt="VOKL One Click: drop a song, pick your voice, press Create Cover" width="760"></p>

<p align="center"><b><a href="assets/vokl-promo.mp4">▶ Watch the 1-minute VOKL video (with sound)</a></b></p>

It's a native Mac app written in Rust ([egui](https://github.com/emilk/egui)), driving open-source audio tools under the hood:

- **Stem separation** with [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-Roformer, Mel-Roformer karaoke and MDX-Net models)
- **Voice conversion** with RVC, through the bundled **rvc-fast** engine (ONNX Runtime + CoreML, tuned for Apple Silicon) or, optionally, [rvc-cli](https://github.com/blaisewf/rvc-cli) (PyTorch)
- **Mixing and export** with [ffmpeg](https://ffmpeg.org)

## What it does

| Tab | What you get |
|---|---|
| **One Click** | Song in, cover out. Separates vocals from the instrumental (and, for the *Full* and *No BGV* styles, the lead from the backing vocals), converts the voice, then drops you into a mixer with the new vocal, the original vocal (muted, for A/B), the instrumental and, in *Full*, the original backing vocals. Set levels, mute/solo, shape the vocal with Vocal FX, and export WAV or MP3. **The export is rendered through the same mixer as the preview**, so levels, mute/solo and Vocal FX end up in the file exactly as you heard them. |
| **Separate** | Just the stems: vocal / instrumental, lead / backing vocals, or lead vs. (instrumental + BGV). "Best" uses Roformer models, "Fast" uses MDX-Net. **Export All** saves every stem to a folder. |
| **Convert** | Re-sing an a cappella in your chosen voice. Pitch shift in semitones, Subtle / Balanced / Heavy presets, and advanced controls for index rate and Clarity (consonant/breath protection, which works when an index is used). Audio Cleanup and Pitch Detection are rvc-cli-only and are greyed out with the default engine. |
| **Vocal FX** | Inside One Click's mixer: gate, drive, compressor presets, EQ (Presence, Warm, Bright, Radio, De-Ess), reverb (Room to Cathedral) and delay on the new vocal, previewed in real time and included in the export. A default vocal chain is on from the start, so it is applied to exports even if you never open the FX panel; switch the effects off there for a dry vocal. |
| **Combine** | Put a vocal, an instrumental and optional BGVs back together with your own levels. |
| **Settings** | Your voice model, the conversion engine, and where every tool lives, with a fix for anything that's missing. |

## Requirements

- A Mac with **Apple Silicon** (M1 or later) and **macOS 14 Sonoma or later** (current PyTorch and ONNX Runtime wheels need it). Intel Macs may work but everything runs on the CPU and is much slower.
- About **2 GB** of disk for the tools and models, plus 1-2 GB for separation models, which download the first time you use them. The optional rvc-cli engine needs several GB more.
- [Homebrew](https://brew.sh) (used to install ffmpeg and, if needed, Python 3.11)
- Stable [Rust](https://rustup.rs) and Xcode Command Line Tools (`xcode-select --install`), to build the app
- **Your own RVC voice model**

## Install

```bash
git clone https://github.com/ashworthiv/VOKL.git
cd VOKL
./scripts/setup.sh          # ffmpeg, Python env, audio-separator, rvc-fast + its models (a few minutes)
./scripts/bundle.sh         # builds dist/VOKL.app
open dist/VOKL.app          # or drag it into /Applications first
```

`setup.sh` installs everything into `~/Library/Application Support/VOKL/runtime`, a self-contained folder that VOKL checks automatically. It doesn't touch your system Python, and it's safe to re-run (it skips whatever is already done). Run `./scripts/setup.sh --help` for options.

The app is ad-hoc signed, not notarized. A copy you built yourself normally opens fine. If you copied it from somewhere else and macOS refuses to open it, go to **System Settings → Privacy & Security**, scroll to the message about VOKL and click **Open Anyway** (on macOS 15 and later, right-click → Open no longer bypasses this). Or remove the quarantine flag in Terminal: `xattr -dr com.apple.quarantine /Applications/VOKL.app`.

## Quick start

1. **Choose a voice.** Open **Settings** (or click *Choose a voice model (.pth or .onnx)* on any tab) and pick your model. If you have an `.index` file with the same name in the same folder, VOKL picks it up too.
2. **One Click:** drop a song onto the window and choose **one** output style: *Simple* converts the whole vocal, backing vocals included; *Full* converts the lead and keeps the original backing vocals as their own track; *No BGV* converts the lead and drops the harmonies. Set the pitch if the voice needs to sit higher or lower, and hit **Create Cover**. When it's done, balance the faders, open **Vocal FX**, and **Export**. To try another style, use **Start New** and run it again.
3. **Separate:** drop a song, pick a mode and quality, **Start Separation**. Play each stem, save them all with **Export All**, or send the lead vocal straight to **Convert**.
4. **Convert:** drop a dry vocal (separated or recorded), pick a preset, **Convert**. Use *Balanced* to start; *Heavy* leans harder on the voice model's index, *Subtle* keeps more of the original performance.
5. **Combine:** drop a vocal and an instrumental (and BGVs if you have them), set the levels, **Combine**.

**Export format.** Mix exports are 44.1 kHz, 16-bit stereo WAV (or MP3 encoded from that), whatever rate the voice model produces (32/40/48 kHz stems are resampled to 44.1 kHz when mixed). A transparent peak limiter on the master keeps the mix at or below -1 dBFS: anything under that passes untouched, so it only acts on peaks that would otherwise clip.

Spacebar plays and pauses. Every save and export dialog opens in your output folder (`~/Music/VOKL` by default, created on first export; choose another in Settings).

## Voice models

VOKL uses standard **RVC v1/v2** voice models, the kind produced by the [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) or [Applio](https://github.com/IAHispano/Applio). A model is usually a small `.pth` file (50-100 MB) plus an optional `.index` file.

- **Train your own** from 10+ minutes of clean, dry vocals of a voice you have the rights to (your own voice is the obvious choice), using the RVC WebUI or Applio. Keep the small inference `.pth` from the `weights/` folder and the `added_*.index` file.
- **The default engine (rvc-fast) needs ONNX.** Convert your `.pth` once:

  ```bash
  "$HOME/Library/Application Support/VOKL/runtime/venv/bin/rvc-fast" convert-model ~/Voices/MyVoice/MyVoice.pth
  ```

  This writes `MyVoice.onnx` next to the `.pth`. Choose either file in VOKL; it finds the other one in the same folder. Only models trained with pitch guidance (the norm for singing models) are supported. `.pth` files are Python pickles, so only convert models from sources you trust.
- **Or use the rvc-cli engine**, which runs `.pth` models directly (see below).

## Conversion engines

| Engine | Model file | License | Notes |
|---|---|---|---|
| **rvc-fast** (default, bundled in [`engine/rvc-fast`](engine/rvc-fast)) | `.onnx` | MIT (code) | ONNX Runtime + CoreML on Apple Silicon. Always uses RMVPE for pitch. The first conversion compiles CoreML kernels (30-60 s), later ones are quick. |
| **rvc-cli** (optional) | `.pth` | **CC BY-NC 4.0, non-commercial only** | Third-party, PyTorch-based. **Runs on the CPU only** on Macs, so it is much slower. Adds the Pitch Detection choice (RMVPE / CREPE / CREPE-tiny) and Audio Cleanup. Needs Python 3.10 or 3.11. Not included in VOKL. |

**About licenses, in one sentence:** VOKL's and rvc-fast's code is MIT, but the default pitch model (`rmvpe.onnx`) is published for research use only, the ContentVec model (`vec-768-layer-12.onnx`) comes from a repository tagged GPL-3.0, and the stem-separation weights have no stated license, so check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before releasing anything commercially.

To add rvc-cli:

```bash
./scripts/setup.sh --with-rvc-cli
```

This clones [blaisewf/rvc-cli](https://github.com/blaisewf/rvc-cli) at a pinned commit into the runtime folder after asking you to accept its license. **rvc-cli is licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may not use it, or audio made with it, commercially.** It is no longer actively maintained. Then select *rvc-cli (PyTorch)* in Settings.

## Where things live

| What | Where |
|---|---|
| Settings | `~/Library/Application Support/VOKL/settings.json` |
| Tools installed by `setup.sh` | `~/Library/Application Support/VOKL/runtime/` (`venv/`, `models/`, `rvc-cli/`) |
| Separation models (auto-downloaded) | `~/Library/Application Support/VOKL/separator-models/` |
| Work files: one `vokl-run-*` folder per run. Each tab keeps its latest run; older runs are removed when the tab runs again, by **Start New** (One Click only) and at launch. VOKL never deletes anything else there. | `~/Library/Application Support/VOKL/vokl-work/` |
| Where save/export dialogs open | `~/Music/VOKL/` (changeable in Settings; an existing `~/Music/Separated` folder from older builds keeps being used) |

VOKL finds each tool in this order: the path you set in **Settings**, then the `setup.sh` install, then your `PATH`, then common Homebrew and Python locations. Set `VOKL_HOME` to keep all of the above in a different folder (both `setup.sh` and the app honor it).

## Troubleshooting

- **A button is greyed out.** The line under it says why, with a link to Settings. Every missing piece shows a red dot in Settings, with the fix next to it.
- **"Choose a voice model (.pth or .onnx)".** No voice is selected yet. VOKL never picks one for you.
- **"The fast engine needs an .onnx voice model".** You chose a `.pth`. Convert it with `rvc-fast convert-model` (above) or switch the engine to rvc-cli.
- **"ffmpeg not found".** Run `brew install ffmpeg`, then click **Re-check** in Settings (VOKL also re-checks when you switch back to its window).
- **"audio-separator not found" / "rvc-fast engine is not installed".** Run `./scripts/setup.sh`. If you installed them yourself, point Settings at the executables.
- **First separation or conversion is slow.** Separation models download on first use (several hundred MB each) and CoreML compiles on the first conversion. Both are one-time costs.
- **The converted voice sounds off-key.** Use the Pitch control: roughly +12 for a male voice model singing a female vocal, -12 the other way round.
- **No sound.** If the Mac has no audio output device, VOKL disables playback and says so; separation, conversion and export still work.
- **Something failed.** The status bar shows the tool's own error line. For more detail, run the app from Terminal: `dist/VOKL.app/Contents/MacOS/VOKL`. It prints which tool paths it's using at startup.

## Responsible use

Only convert voices that are your own or that you have explicit permission to use. Don't use VOKL to impersonate real people, to deceive, or to release vocals in someone else's voice without their consent. Laws on voice likeness vary by country and state, and you're responsible for what you make. Respect the licenses of the models you download (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Some of the support models are published for research use only.

## Build from source

```bash
cargo test                       # unit tests
cargo build --release            # target/release/vokl
./scripts/bundle.sh              # dist/VOKL.app, ad-hoc signed
./scripts/bundle.sh --universal  # Apple Silicon + Intel (needs both rustup targets)
SIGN_ID="Developer ID Application: …" ./scripts/bundle.sh   # sign for distribution
```

The bundle identifier is `com.vokl.app`; change it in `macos/Info.plist` if you ship your own build.

## Credits

VOKL stands on the shoulders of:

- [RVC-Project / Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): the RVC model and ONNX synthesizer (MIT)
- [Applio](https://github.com/IAHispano/Applio): RMVPE implementation used by rvc-fast (MIT)
- [RMVPE](https://github.com/Dream-High/RMVPE) pitch estimation (Apache-2.0) and [ContentVec](https://github.com/auspicious3000/contentvec) (MIT)
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) and the [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) community models
- [rvc-cli](https://github.com/blaisewf/rvc-cli) (optional engine)
- [ONNX Runtime](https://onnxruntime.ai), [ffmpeg](https://ffmpeg.org), [egui](https://github.com/emilk/egui), [rodio](https://github.com/RustAudio/rodio)

## License

MIT. See [LICENSE](LICENSE). Third-party code and the models that `setup.sh` downloads have their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
