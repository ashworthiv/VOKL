use eframe::egui::{self, Color32, RichText, Pos2, Rounding, Stroke, Vec2, FontId, FontFamily};
use rodio::{OutputStream, OutputStreamHandle, Sink, Source};
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::{Instant, Duration};

mod config;

// ═══════════════════════════════════════════════════════════════════════════
// EXTERNAL TOOLS - resolved paths shared with worker threads
// ═══════════════════════════════════════════════════════════════════════════

/// Snapshot of resolved tool locations. Worker threads and free functions
/// read it through `tool_command`, so the paths never have to be threaded
/// through every helper's signature.
#[derive(Clone, Default)]
struct ToolPaths {
    ffmpeg: Option<PathBuf>,
    ffprobe: Option<PathBuf>,
    audio_separator: Option<PathBuf>,
    separator_models_dir: Option<PathBuf>,
    child_path: std::ffi::OsString,
}

static TOOL_PATHS: Mutex<Option<ToolPaths>> = Mutex::new(None);

fn publish_tool_paths(env: &config::Environment) {
    let tools = ToolPaths {
        ffmpeg: env.ffmpeg.path().map(PathBuf::from),
        ffprobe: env.ffprobe.path().map(PathBuf::from),
        audio_separator: env.audio_separator.path().map(PathBuf::from),
        separator_models_dir: Some(env.separator_models_dir.clone()),
        child_path: env.child_path.clone(),
    };
    *TOOL_PATHS.lock().unwrap_or_else(|e| e.into_inner()) = Some(tools);
}

fn tool_paths() -> ToolPaths {
    TOOL_PATHS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

#[derive(Clone, Copy)]
enum Tool {
    Ffmpeg,
    Ffprobe,
}

/// A `Command` for ffmpeg/ffprobe at the resolved location, with a `PATH`
/// that works for apps launched from Finder. If the tool was not found the
/// bare name is used, so spawning fails with a normal error the caller reports.
fn tool_command(tool: Tool) -> Command {
    let tools = tool_paths();
    let (path, name) = match tool {
        Tool::Ffmpeg => (tools.ffmpeg, "ffmpeg"),
        Tool::Ffprobe => (tools.ffprobe, "ffprobe"),
    };
    let mut cmd = Command::new(path.unwrap_or_else(|| PathBuf::from(name)));
    if !tools.child_path.is_empty() {
        cmd.env("PATH", &tools.child_path);
    }
    cmd
}

/// audio-separator with a persistent model cache (its default is /tmp, which
/// macOS clears, so every reboot would re-download ~1 GB of weights).
fn audio_separator_command() -> Command {
    let tools = tool_paths();
    let mut cmd = Command::new(tools.audio_separator.unwrap_or_else(|| PathBuf::from("audio-separator")));
    if !tools.child_path.is_empty() {
        cmd.env("PATH", &tools.child_path);
    }
    if std::env::var_os("AUDIO_SEPARATOR_MODEL_DIR").is_none() {
        if let Some(dir) = tools.separator_models_dir {
            let _ = std::fs::create_dir_all(&dir);
            cmd.arg("--model_file_dir").arg(dir);
        }
    }
    cmd
}

/// Everything a worker thread needs to run one voice conversion.
#[derive(Clone)]
enum EngineCommand {
    /// Bundled rvc-fast (ONNX Runtime + CoreML).
    Fast { exe: PathBuf, model: PathBuf, rmvpe: PathBuf, contentvec: PathBuf },
    /// Optional rvc-cli checkout (PyTorch), run with its own venv.
    Cli { dir: PathBuf, pth: PathBuf },
}

#[derive(Clone)]
struct ConversionJob {
    engine: EngineCommand,
    index: Option<PathBuf>,
    pitch: i32,
    f0_method: String,
    index_rate: f32,
    volume_envelope: f32,
    protect: f32,
    clean_audio: bool,
    clean_strength: f32,
    child_path: std::ffi::OsString,
}

impl ConversionJob {
    fn command(&self, input: &str, output: &str) -> Command {
        let mut cmd = match &self.engine {
            EngineCommand::Fast { exe, model, rmvpe, contentvec } => {
                let mut cmd = Command::new(exe);
                cmd.arg("convert")
                    .arg(input)
                    .arg("-o").arg(output)
                    .arg("-m").arg(model)
                    .arg("--f0-model").arg(rmvpe)
                    .arg("--hubert").arg(contentvec)
                    .arg("-p").arg(self.pitch.to_string())
                    .arg("--index-rate").arg(format!("{:.2}", self.index_rate))
                    .arg("--protect").arg(format!("{:.3}", self.protect));
                if let Some(index) = &self.index {
                    cmd.arg("-i").arg(index);
                }
                cmd
            }
            EngineCommand::Cli { dir, pth } => {
                let mut cmd = Command::new(dir.join("venv").join("bin").join("python"));
                cmd.current_dir(dir)
                    .env("OMP_NUM_THREADS", "1")
                    .env("FAISS_OPT_LEVEL", "generic")
                    .arg(dir.join("rvc_cli.py"))
                    .arg("infer")
                    .arg("--pitch").arg(self.pitch.to_string())
                    .arg("--f0_method").arg(&self.f0_method)
                    .arg("--index_rate").arg(format!("{:.2}", self.index_rate))
                    .arg("--volume_envelope").arg(format!("{:.2}", self.volume_envelope))
                    .arg("--protect").arg(format!("{:.3}", self.protect))
                    .arg("--input_path").arg(input)
                    .arg("--output_path").arg(output)
                    .arg("--pth_path").arg(pth);
                // rvc-cli requires --index_path; an empty value means "no index".
                cmd.arg("--index_path").arg(self.index.as_deref().unwrap_or(std::path::Path::new("")));
                if self.clean_audio {
                    cmd.args(["--clean_audio", "True", "--clean_strength", &format!("{:.1}", self.clean_strength)]);
                }
                cmd
            }
        };
        if !self.child_path.is_empty() {
            cmd.env("PATH", &self.child_path);
        }
        cmd
    }
}

/// Run a child process, calling `on_line` for every line it prints on stdout
/// or stderr (split on `\r` too, so tqdm-style progress bars arrive live).
/// Both pipes are drained, so a chatty child can never block on a full pipe.
/// On failure the error carries the last lines of output, so the UI can say
/// what actually went wrong instead of a bare "failed".
fn run_streaming(mut cmd: Command, what: &str, mut on_line: impl FnMut(&str)) -> Result<(), String> {
    use std::io::Read;
    use std::sync::mpsc;

    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start {}: {}. Check Settings.", what, e))?;

    let (tx, rx) = mpsc::channel::<String>();
    let mut readers = Vec::new();
    let pipes: Vec<Box<dyn Read + Send>> = [
        child.stdout.take().map(|p| Box::new(p) as Box<dyn Read + Send>),
        child.stderr.take().map(|p| Box::new(p) as Box<dyn Read + Send>),
    ]
    .into_iter()
    .flatten()
    .collect();
    for mut pipe in pipes {
        let tx = tx.clone();
        readers.push(thread::spawn(move || {
            let mut buf = [0u8; 4096];
            let mut line: Vec<u8> = Vec::new();
            loop {
                let n = match pipe.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                for &b in &buf[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !line.is_empty() {
                            let _ = tx.send(String::from_utf8_lossy(&line).trim().to_string());
                            line.clear();
                        }
                    } else {
                        line.push(b);
                    }
                }
            }
            if !line.is_empty() {
                let _ = tx.send(String::from_utf8_lossy(&line).trim().to_string());
            }
        }));
    }
    drop(tx);

    let mut tail: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    for line in rx {
        if line.is_empty() {
            continue;
        }
        on_line(&line);
        if tail.len() == 6 {
            tail.pop_front();
        }
        tail.push_back(line);
    }
    for r in readers {
        let _ = r.join();
    }

    let status = child.wait().map_err(|e| format!("{} did not finish: {}", what, e))?;
    if status.success() {
        return Ok(());
    }
    // Prefer a line that looks like the actual error.
    let detail = tail
        .iter()
        .rev()
        .find(|l| l.to_lowercase().contains("error"))
        .or_else(|| tail.back())
        .cloned()
        .unwrap_or_else(|| format!("exit status {}", status));
    Err(format!("{} failed: {}", what, detail))
}

/// Parse a percentage like "Processing:  42%|████" from a progress line.
fn parse_progress_percent(line: &str) -> Option<f32> {
    let pct_idx = line.find('%')?;
    let before = &line[..pct_idx];
    let num: String = before
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ' ')
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    num.trim().parse::<f32>().ok()
}

// ═══════════════════════════════════════════════════════════════════════════
// DYNAMIC VOLUME MIXER - Mixes 3 audio sources with real-time volume control
// ═══════════════════════════════════════════════════════════════════════════

/// Atomic f32 wrapper for lock-free parameter control
struct AtomicF32(AtomicU32);

impl AtomicF32 {
    fn new(val: f32) -> Self {
        Self(AtomicU32::new(val.to_bits()))
    }
    fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    fn store(&self, val: f32) {
        self.0.store(val.to_bits(), Ordering::Relaxed);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// COMPRESSOR PRESETS
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Debug)]
enum CompressorPreset {
    Off,
    Gentle,
    Vocal,
    Aggressive,
    Limiter,
}

impl CompressorPreset {
    fn label(&self) -> &'static str {
        match self {
            CompressorPreset::Off => "Off",
            CompressorPreset::Gentle => "Gentle",
            CompressorPreset::Vocal => "Vocal",
            CompressorPreset::Aggressive => "Aggressive",
            CompressorPreset::Limiter => "Limiter",
        }
    }

    // Returns (threshold_db, ratio, attack_ms, release_ms)
    // Thresholds are relative to full scale - lower = more compression
    fn params(&self) -> (f32, f32, f32, f32) {
        match self {
            CompressorPreset::Off => (0.0, 1.0, 10.0, 100.0),
            // Gentle: light compression, preserves dynamics
            CompressorPreset::Gentle => (-35.0, 2.0, 15.0, 200.0),
            // Vocal: classic vocal compression, evens out performance
            CompressorPreset::Vocal => (-30.0, 3.5, 10.0, 150.0),
            // Aggressive: heavy compression for consistent level
            CompressorPreset::Aggressive => (-25.0, 6.0, 5.0, 100.0),
            // Limiter: brick wall limiting for peaks
            CompressorPreset::Limiter => (-18.0, 20.0, 0.5, 40.0),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// EQ PRESETS (3-band: low, mid, high)
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Debug)]
enum EqPreset {
    Off,
    VocalPresence,   // Cut lows, boost upper mids for clarity
    VocalWarm,       // Boost low-mids for warmth
    VocalBright,     // Boost highs for air
    VocalRadio,      // Classic radio voice (cut lows, boost mids)
    DeEss,           // Reduce sibilance (cut highs)
}

impl EqPreset {
    fn label(&self) -> &'static str {
        match self {
            EqPreset::Off => "Off",
            EqPreset::VocalPresence => "Presence",
            EqPreset::VocalWarm => "Warm",
            EqPreset::VocalBright => "Bright",
            EqPreset::VocalRadio => "Radio",
            EqPreset::DeEss => "De-Ess",
        }
    }

    // Returns (low_gain_db, mid_gain_db, high_gain_db)
    // Low: 200Hz, Mid: 2kHz, High: 8kHz
    // Higher values for more audible effect
    fn params(&self) -> (f32, f32, f32) {
        match self {
            EqPreset::Off => (0.0, 0.0, 0.0),
            EqPreset::VocalPresence => (-5.0, 4.0, 3.0),    // Cut mud, boost presence
            EqPreset::VocalWarm => (4.0, 2.0, -2.0),        // Add warmth
            EqPreset::VocalBright => (-2.0, 1.0, 6.0),      // Add air/sparkle
            EqPreset::VocalRadio => (-10.0, 6.0, 4.0),      // Classic radio
            EqPreset::DeEss => (0.0, 0.0, -8.0),            // Reduce sibilance
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// REVERB PRESETS
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Debug)]
enum ReverbPreset {
    Off,
    Room,
    Hall,
    Plate,
    Cathedral,
}

impl ReverbPreset {
    fn label(&self) -> &'static str {
        match self {
            ReverbPreset::Off => "Off",
            ReverbPreset::Room => "Room",
            ReverbPreset::Hall => "Hall",
            ReverbPreset::Plate => "Plate",
            ReverbPreset::Cathedral => "Cathedral",
        }
    }

    // Returns (room_size, damping, default_wet)
    // room_size: 0.0-1.0, controls feedback/decay length (higher = longer decay)
    // damping: 0.0-1.0, controls high freq absorption (higher = darker/shorter)
    // Vocal reverb typically: 0.5-2s decay, pre-delay 10-30ms
    fn params(&self) -> (f32, f32, f32) {
        match self {
            ReverbPreset::Off => (0.0, 0.0, 0.0),
            // Room: tight, intimate (0.8-1.2s decay) - good for upfront vocals
            ReverbPreset::Room => (0.75, 0.5, 0.25),
            // Hall: spacious, natural (1.5-2s decay) - classic vocal sound
            ReverbPreset::Hall => (0.88, 0.35, 0.30),
            // Plate: smooth, bright (1.2-1.8s decay) - studio vocal standard
            ReverbPreset::Plate => (0.82, 0.25, 0.35),
            // Cathedral: huge, ethereal (3-5s decay) - ballads, dramatic
            ReverbPreset::Cathedral => (0.96, 0.15, 0.40),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DELAY PRESETS
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Debug)]
enum DelayPreset {
    Off,
    Slap,
    Short,
    Quarter,
    Dotted,
}

impl DelayPreset {
    fn label(&self) -> &'static str {
        match self {
            DelayPreset::Off => "Off",
            DelayPreset::Slap => "Slap",
            DelayPreset::Short => "Short",
            DelayPreset::Quarter => "1/4",
            DelayPreset::Dotted => "Dotted",
        }
    }

    // Returns (delay_ms, feedback, default_wet)
    // Slapback: 60-120ms, 0-10% feedback - adds thickness without obvious echo
    // Rhythmic delays: sync to tempo, 20-40% feedback - creates groove
    // Based on ~120 BPM: quarter=500ms, eighth=250ms, dotted eighth=375ms
    fn params(&self) -> (f32, f32, f32) {
        match self {
            DelayPreset::Off => (0.0, 0.0, 0.0),
            // Slap: classic slapback, adds depth without obvious echo
            DelayPreset::Slap => (85.0, 0.08, 0.30),
            // Short: subtle rhythmic delay
            DelayPreset::Short => (180.0, 0.20, 0.25),
            // Quarter: half-beat delay at ~120bpm, rhythmic bounce
            DelayPreset::Quarter => (500.0, 0.30, 0.20),
            // Dotted eighth: classic U2/Edge sound, galloping rhythm
            DelayPreset::Dotted => (375.0, 0.35, 0.25),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DYNAMIC MIXER WITH EFFECTS
// ═══════════════════════════════════════════════════════════════════════════

/// Shared effect parameters (atomic for real-time control)
struct EffectParams {
    // Noise gate (before everything)
    gate_threshold: AtomicF32,  // in dB
    gate_attack: AtomicF32,     // ms
    gate_release: AtomicF32,    // ms

    // Input gain (before compressor)
    input_gain: AtomicF32,  // in dB

    // Compressor
    comp_threshold: AtomicF32,
    comp_ratio: AtomicF32,
    comp_attack: AtomicF32,
    comp_release: AtomicF32,
    comp_gain_reduction: AtomicF32,  // For UI meter (in dB, positive = reduction)

    // EQ (3-band)
    eq_low_gain: AtomicF32,   // Low shelf ~200Hz
    eq_mid_gain: AtomicF32,   // Peak ~2kHz
    eq_high_gain: AtomicF32,  // High shelf ~8kHz

    // Reverb
    reverb_size: AtomicF32,
    reverb_damping: AtomicF32,
    reverb_wet: AtomicF32,

    // Delay
    delay_time_ms: AtomicF32,
    delay_feedback: AtomicF32,
    delay_wet: AtomicF32,
}

impl EffectParams {
    /// Frozen copy of the current values (used for offline export).
    fn snapshot(&self) -> Self {
        let c = |a: &AtomicF32| AtomicF32::new(a.load());
        Self {
            gate_threshold: c(&self.gate_threshold),
            gate_attack: c(&self.gate_attack),
            gate_release: c(&self.gate_release),
            input_gain: c(&self.input_gain),
            comp_threshold: c(&self.comp_threshold),
            comp_ratio: c(&self.comp_ratio),
            comp_attack: c(&self.comp_attack),
            comp_release: c(&self.comp_release),
            comp_gain_reduction: c(&self.comp_gain_reduction),
            eq_low_gain: c(&self.eq_low_gain),
            eq_mid_gain: c(&self.eq_mid_gain),
            eq_high_gain: c(&self.eq_high_gain),
            reverb_size: c(&self.reverb_size),
            reverb_damping: c(&self.reverb_damping),
            reverb_wet: c(&self.reverb_wet),
            delay_time_ms: c(&self.delay_time_ms),
            delay_feedback: c(&self.delay_feedback),
            delay_wet: c(&self.delay_wet),
        }
    }

    fn new() -> Self {
        // Great vocal preset defaults - all FX enabled with tasteful settings
        // Based on professional vocal chain recommendations
        Self {
            // Gate: Light threshold to remove background noise
            gate_threshold: AtomicF32::new(-40.0),
            gate_attack: AtomicF32::new(1.0),
            gate_release: AtomicF32::new(50.0),

            // Drive: Slight warmth boost (+3 dB)
            input_gain: AtomicF32::new(3.0),

            // Compressor: Vocal preset (-30dB threshold, 3.5:1 ratio)
            comp_threshold: AtomicF32::new(-30.0),
            comp_ratio: AtomicF32::new(3.5),
            comp_attack: AtomicF32::new(10.0),
            comp_release: AtomicF32::new(150.0),
            comp_gain_reduction: AtomicF32::new(0.0),

            // EQ: Vocal Presence preset (-5 low, +4 mid, +3 high)
            eq_low_gain: AtomicF32::new(-5.0),
            eq_mid_gain: AtomicF32::new(4.0),
            eq_high_gain: AtomicF32::new(3.0),

            // Reverb: Plate preset (0.82 size, 0.25 damping, 20% wet)
            reverb_size: AtomicF32::new(0.82),
            reverb_damping: AtomicF32::new(0.25),
            reverb_wet: AtomicF32::new(0.20),

            // Delay: Slap preset (85ms, 8% feedback, 10% wet)
            delay_time_ms: AtomicF32::new(85.0),
            delay_feedback: AtomicF32::new(0.08),
            delay_wet: AtomicF32::new(0.10),
        }
    }
}

/// Stereo stems for the mixer, interleaved 16-bit at `MIX_SAMPLE_RATE`.
/// Shared (`Arc`) so preview seeks and exports reuse one decode. Missing
/// stems are empty.
#[derive(Clone, Default)]
struct MixTracks {
    vocal: Arc<Vec<i16>>,
    inst: Arc<Vec<i16>>,
    bgv: Arc<Vec<i16>>,
    /// The vocal before conversion, mixed dry for A/B comparison.
    original: Arc<Vec<i16>>,
}

impl MixTracks {
    /// Length in stereo frames (the longest stem).
    fn frames(&self) -> usize {
        [&self.vocal, &self.inst, &self.bgv, &self.original].iter().map(|t| t.len() / 2).max().unwrap_or(0)
    }

    fn is_empty(&self) -> bool {
        self.frames() == 0
    }
}

/// Per-track gains shared with the UI thread (already include mute/solo).
#[derive(Clone)]
struct MixGains {
    vocal: Arc<AtomicF32>,
    inst: Arc<AtomicF32>,
    bgv: Arc<AtomicF32>,
    original: Arc<AtomicF32>,
}

/// The mixer runs at a fixed rate; every stem is decoded to it.
const MIX_SAMPLE_RATE: u32 = 44100;

/// Master limiter ceiling: -1 dBFS in 16-bit sample units.
const LIMITER_CEILING: f32 = 0.891_250_9 * 32768.0;

/// Lookahead brick-wall peak limiter on stereo frames (linked channels).
///
/// The gain is exactly 1.0 while the signal stays at or below the ceiling,
/// so material under it passes bit-exact. Above it, the gain ramps down
/// across the lookahead window before the peak (the average of the
/// window-minimum required gains, which is never above the gain the peak
/// needs), is additionally clamped to the required gain (a hard guarantee),
/// and recovers with a smooth exponential release.
struct PeakLimiter {
    ceiling: f32,
    lookahead: usize,
    release_coef: f32,
    /// Frames t..t+L waiting to be output, and the gain each one requires.
    delayed: VecDeque<[f32; 2]>,
    required: VecDeque<f32>,
    required_below_one: usize,
    /// Window minima for the windows that contain the next output frame.
    window_min: VecDeque<f32>,
    window_below_one: usize,
    /// Current gain reduction (1 - gain). Kept as a reduction so the release
    /// decays multiplicatively: as a gain near 1.0, f32 steps would stall.
    reduction: f32,
}

impl PeakLimiter {
    fn new(sample_rate: u32) -> Self {
        let sr = sample_rate as f32;
        Self {
            ceiling: LIMITER_CEILING,
            lookahead: ((sr * 0.0015) as usize).max(1),         // 1.5 ms
            release_coef: (-1.0 / (0.080 * sr)).exp(),           // 80 ms
            delayed: VecDeque::new(),
            required: VecDeque::new(),
            required_below_one: 0,
            window_min: VecDeque::new(),
            window_below_one: 0,
            reduction: 0.0,
        }
    }

    /// Feed one frame; returns the frame from `lookahead` frames ago once primed.
    fn push(&mut self, frame: [f32; 2]) -> Option<[f32; 2]> {
        let peak = frame[0].abs().max(frame[1].abs());
        let req = if peak > self.ceiling { self.ceiling / peak } else { 1.0 };
        if req < 1.0 {
            self.required_below_one += 1;
        }
        self.delayed.push_back(frame);
        self.required.push_back(req);
        if self.delayed.len() <= self.lookahead {
            return None;
        }
        Some(self.emit())
    }

    /// After the input ends: output the frames still in the lookahead buffer.
    fn drain(&mut self) -> Option<[f32; 2]> {
        if self.delayed.is_empty() {
            None
        } else {
            Some(self.emit())
        }
    }

    fn emit(&mut self) -> [f32; 2] {
        // Minimum required gain over the window starting at this frame.
        let m = if self.required_below_one == 0 {
            1.0
        } else {
            self.required.iter().fold(1.0_f32, |a, &b| a.min(b))
        };
        if m < 1.0 {
            self.window_below_one += 1;
        }
        self.window_min.push_back(m);
        if self.window_min.len() > self.lookahead + 1 {
            if let Some(old) = self.window_min.pop_front() {
                if old < 1.0 {
                    self.window_below_one -= 1;
                }
            }
        }
        // Smooth attack: average of the minima of every window containing this frame.
        let attack = if self.window_below_one == 0 {
            1.0
        } else {
            self.window_min.iter().sum::<f32>() / self.window_min.len() as f32
        };
        let req_now = self.required.pop_front().unwrap_or(1.0);
        if req_now < 1.0 {
            self.required_below_one -= 1;
        }
        // Work in the reduction domain (1 - gain): the largest of the release
        // tail, the attack ramp and what this frame requires.
        let mut reduction = (self.reduction * self.release_coef).max(1.0 - attack).max(1.0 - req_now);
        if attack == 1.0 && req_now == 1.0 && reduction < 1e-5 {
            reduction = 0.0; // fully recovered: exactly transparent again
        }
        self.reduction = reduction;
        let gain = 1.0 - reduction;
        let frame = self.delayed.pop_front().unwrap_or([0.0; 2]);
        if gain == 1.0 {
            frame
        } else {
            [frame[0] * gain, frame[1] * gain]
        }
    }
}

/// Second-order section history for one channel of one EQ band.
#[derive(Clone, Copy, Default)]
struct BiquadState {
    x: [f32; 2],
    y: [f32; 2],
}

impl BiquadState {
    /// Run one sample through normalised coefficients `[b0, b1, b2, a1, a2]`.
    fn process(&mut self, c: &[f32; 5], input: f32) -> f32 {
        let y = c[0] * input + c[1] * self.x[0] + c[2] * self.x[1] - c[3] * self.y[0] - c[4] * self.y[1];
        self.x = [input, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// Mixes the stems with real-time volume control, the vocal effects chain and
/// the master limiter, on stereo frames with per-channel filter state. The live
/// preview and the exported file both come from this one source, so an export
/// always sounds like what was previewed.
struct DynamicMixer {
    tracks: MixTracks,
    gains: MixGains,
    /// Next input frame to mix, and one past the last.
    next_frame: usize,
    total_frames: usize,
    sample_rate: u32,
    /// Right-channel sample of the current output frame, not yet returned.
    pending_right: Option<i16>,

    // Effect parameters (shared with UI)
    effect_params: Arc<EffectParams>,

    // Gate state (linked stereo detection)
    gate_envelope: f32,
    gate_gain: f32,

    // Compressor state (linked stereo detection)
    comp_envelope: f32,

    // EQ: [channel][band] for low shelf, mid peak, high shelf
    eq_state: [[BiquadState; 3]; 2],

    // Comb-filter reverb, per channel
    reverb_buffers: [Vec<Vec<f32>>; 2],
    reverb_indices: [Vec<usize>; 2],

    // Delay line per channel (in frames)
    delay_buffers: [Vec<f32>; 2],
    delay_write_pos: usize,

    limiter: PeakLimiter,
}

impl DynamicMixer {
    /// `start_frame` lets the preview start mid-song without copying stems.
    fn new(tracks: MixTracks, gains: MixGains, effect_params: Arc<EffectParams>, sample_rate: u32, start_frame: usize) -> Self {
        // Comb lengths in frames (~54-71 ms): 1-3 second tails. The right
        // channel is offset slightly for stereo width.
        let comb_lengths: [usize; 8] = [2399, 2539, 2647, 2749, 2857, 2927, 3033, 3137];
        let combs = |offset: usize| -> Vec<Vec<f32>> { comb_lengths.iter().map(|&len| vec![0.0; len + offset]).collect() };
        let total_frames = tracks.frames();
        Self {
            tracks,
            gains,
            next_frame: start_frame.min(total_frames),
            total_frames,
            sample_rate,
            pending_right: None,
            effect_params,
            gate_envelope: 0.0,
            gate_gain: 1.0,
            comp_envelope: 0.0,
            eq_state: [[BiquadState::default(); 3]; 2],
            reverb_buffers: [combs(0), combs(23)],
            reverb_indices: [vec![0; comb_lengths.len()], vec![0; comb_lengths.len()]],
            // Max 2 seconds of delay
            delay_buffers: [vec![0.0; sample_rate as usize * 2], vec![0.0; sample_rate as usize * 2]],
            delay_write_pos: 0,
            limiter: PeakLimiter::new(sample_rate),
        }
    }

    fn process_gate(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let threshold_db = self.effect_params.gate_threshold.load();
        let attack_ms = self.effect_params.gate_attack.load();
        let release_ms = self.effect_params.gate_release.load();

        // Gate is off if threshold is very low
        if threshold_db <= -55.0 {
            return frame;
        }

        let threshold = 10.0_f32.powf(threshold_db / 20.0) * 32768.0;
        let attack_coef = (-1.0 / (attack_ms * self.sample_rate as f32 / 1000.0)).exp();
        let release_coef = (-1.0 / (release_ms * self.sample_rate as f32 / 1000.0)).exp();

        let input_abs = frame[0].abs().max(frame[1].abs());

        // Envelope follower
        if input_abs > self.gate_envelope {
            self.gate_envelope = attack_coef * self.gate_envelope + (1.0 - attack_coef) * input_abs;
        } else {
            self.gate_envelope = release_coef * self.gate_envelope + (1.0 - release_coef) * input_abs;
        }

        // Smooth open/close (per-frame coefficients, ~23 ms open / ~45 ms close)
        let target_gain = if self.gate_envelope > threshold { 1.0 } else { 0.0 };
        let coef = if target_gain > self.gate_gain { 0.998 } else { 0.999 };
        self.gate_gain = coef * self.gate_gain + (1.0 - coef) * target_gain;

        [frame[0] * self.gate_gain, frame[1] * self.gate_gain]
    }

    fn process_compressor(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let threshold_db = self.effect_params.comp_threshold.load();
        let ratio = self.effect_params.comp_ratio.load();
        let attack_ms = self.effect_params.comp_attack.load();
        let release_ms = self.effect_params.comp_release.load();

        if ratio <= 1.0 {
            return frame; // Bypass
        }

        let threshold = 10.0_f32.powf(threshold_db / 20.0) * 32768.0;
        let attack_coef = (-1.0 / (attack_ms * self.sample_rate as f32 / 1000.0)).exp();
        let release_coef = (-1.0 / (release_ms * self.sample_rate as f32 / 1000.0)).exp();

        let input_abs = frame[0].abs().max(frame[1].abs());

        // Envelope follower
        if input_abs > self.comp_envelope {
            self.comp_envelope = attack_coef * self.comp_envelope + (1.0 - attack_coef) * input_abs;
        } else {
            self.comp_envelope = release_coef * self.comp_envelope + (1.0 - release_coef) * input_abs;
        }

        // Auto makeup gain: compensate for expected average gain reduction
        let makeup_db = (-threshold_db * (1.0 - 1.0 / ratio) * 0.5).min(12.0);
        let makeup_gain = 10.0_f32.powf(makeup_db / 20.0);

        let gain = if self.comp_envelope > threshold {
            let over_db = 20.0 * (self.comp_envelope / threshold).log10();
            let gain_reduction_db = over_db * (1.0 - 1.0 / ratio);
            // Store gain reduction for UI meter
            self.effect_params.comp_gain_reduction.store(gain_reduction_db);
            10.0_f32.powf(-gain_reduction_db / 20.0)
        } else {
            self.effect_params.comp_gain_reduction.store(0.0);
            1.0
        };

        [frame[0] * gain * makeup_gain, frame[1] * gain * makeup_gain]
    }

    /// RBJ cookbook coefficients for the three bands, normalised by a0.
    fn eq_coefficients(&self, low_db: f32, mid_db: f32, high_db: f32) -> [[f32; 5]; 3] {
        let sr = self.sample_rate as f32;
        let norm = |b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32| [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
        let shelf = |gain_db: f32, freq: f32, high: bool| {
            let a = 10.0_f32.powf(gain_db / 40.0);
            let w0 = 2.0 * std::f32::consts::PI * freq / sr;
            let alpha = w0.sin() / 2.0 * 2.0_f32.sqrt(); // shelf slope S = 1
            let cos_w0 = w0.cos();
            let k = 2.0 * a.sqrt() * alpha;
            if high {
                norm(
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 + k),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 - k),
                    (a + 1.0) - (a - 1.0) * cos_w0 + k,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
                    (a + 1.0) - (a - 1.0) * cos_w0 - k,
                )
            } else {
                norm(
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 + k),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0),
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 - k),
                    (a + 1.0) + (a - 1.0) * cos_w0 + k,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0),
                    (a + 1.0) + (a - 1.0) * cos_w0 - k,
                )
            }
        };
        let peak = |gain_db: f32, freq: f32, q: f32| {
            let a = 10.0_f32.powf(gain_db / 40.0);
            let w0 = 2.0 * std::f32::consts::PI * freq / sr;
            let alpha = w0.sin() / (2.0 * q);
            let cos_w0 = w0.cos();
            norm(1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a)
        };
        [shelf(low_db, 200.0, false), peak(mid_db, 2000.0, 1.0), shelf(high_db, 8000.0, true)]
    }

    fn process_eq(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let gains_db = [
            self.effect_params.eq_low_gain.load(),
            self.effect_params.eq_mid_gain.load(),
            self.effect_params.eq_high_gain.load(),
        ];
        if gains_db.iter().all(|g| g.abs() < 0.1) {
            return frame;
        }
        let coefs = self.eq_coefficients(gains_db[0], gains_db[1], gains_db[2]);
        let mut out = frame;
        for (ch, sample) in out.iter_mut().enumerate() {
            for band in 0..3 {
                if gains_db[band].abs() >= 0.1 {
                    *sample = self.eq_state[ch][band].process(&coefs[band], *sample);
                }
            }
        }
        out
    }

    fn process_reverb(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let room_size = self.effect_params.reverb_size.load();
        let damping = self.effect_params.reverb_damping.load();
        let wet = self.effect_params.reverb_wet.load();

        if wet <= 0.001 || room_size <= 0.001 {
            return frame;
        }

        let feedback = room_size * 0.85 * (1.0 - damping * 0.4);
        let mut out = frame;
        for (ch, sample) in out.iter_mut().enumerate() {
            let combs = &mut self.reverb_buffers[ch];
            let indices = &mut self.reverb_indices[ch];
            let mut reverb_out = 0.0;
            for (buffer, idx) in combs.iter_mut().zip(indices.iter_mut()) {
                let delayed = buffer[*idx];
                reverb_out += delayed;
                buffer[*idx] = *sample * 0.5 + delayed * feedback;
                *idx = (*idx + 1) % buffer.len();
            }
            reverb_out /= combs.len() as f32 * 0.5;
            // Additive mix: keep the full dry signal, add the wet reverb on top
            *sample += reverb_out * wet * 2.0;
        }
        out
    }

    fn process_delay(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let delay_ms = self.effect_params.delay_time_ms.load();
        let feedback = self.effect_params.delay_feedback.load();
        let wet = self.effect_params.delay_wet.load();
        let len = self.delay_buffers[0].len();
        let write = self.delay_write_pos;
        self.delay_write_pos = (write + 1) % len;

        if wet <= 0.001 || delay_ms <= 1.0 {
            // Keep the line filled so switching the delay on doesn't click
            for ch in 0..2 {
                self.delay_buffers[ch][write] = frame[ch];
            }
            return frame;
        }

        let delay_frames = (((delay_ms / 1000.0) * self.sample_rate as f32) as usize).clamp(1, len - 1);
        let read = (write + len - delay_frames) % len;
        let mut out = frame;
        for ch in 0..2 {
            let delayed = self.delay_buffers[ch][read];
            self.delay_buffers[ch][write] = frame[ch] + delayed * feedback;
            // Additive mix: keep the full dry signal, add the wet delay on top
            out[ch] = frame[ch] + delayed * wet * 1.5;
        }
        out
    }

    /// Mix one stereo frame (before the master limiter).
    fn mix_frame(&mut self, f: usize) -> [f32; 2] {
        let at = |t: &Arc<Vec<i16>>, ch: usize| t.get(2 * f + ch).copied().unwrap_or(0) as f32;
        let v_vol = self.gains.vocal.load();
        let i_vol = self.gains.inst.load();
        let b_vol = self.gains.bgv.load();
        let o_vol = self.gains.original.load();

        // Effects chain on the NEW VOCAL ONLY: Gate -> Drive -> Compressor -> EQ -> Delay -> Reverb -> Volume
        let mut lead = [at(&self.tracks.vocal, 0), at(&self.tracks.vocal, 1)];
        lead = self.process_gate(lead);
        let drive = 10.0_f32.powf(self.effect_params.input_gain.load() / 20.0);
        lead = [lead[0] * drive, lead[1] * drive];
        lead = self.process_compressor(lead);
        lead = self.process_eq(lead);
        lead = self.process_delay(lead);
        lead = self.process_reverb(lead);

        let mut out = [0.0_f32; 2];
        for (ch, o) in out.iter_mut().enumerate() {
            // Processed vocal plus dry BGV, instrumental and original vocal
            *o = lead[ch] * v_vol
                + at(&self.tracks.bgv, ch) * b_vol
                + at(&self.tracks.inst, ch) * i_vol
                + at(&self.tracks.original, ch) * o_vol;
        }
        out
    }
}

impl Iterator for DynamicMixer {
    type Item = i16;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(right) = self.pending_right.take() {
            return Some(right);
        }
        let frame = loop {
            if self.next_frame < self.total_frames {
                let mixed = self.mix_frame(self.next_frame);
                self.next_frame += 1;
                if let Some(out) = self.limiter.push(mixed) {
                    break out;
                }
            } else {
                break self.limiter.drain()?;
            }
        };
        // The limiter keeps every sample within the ceiling; rounding only
        // matters for non-integer values (faders, effects).
        let to_i16 = |x: f32| x.round().clamp(-32768.0, 32767.0) as i16;
        self.pending_right = Some(to_i16(frame[1]));
        Some(to_i16(frame[0]))
    }
}

impl Source for DynamicMixer {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        2 // Stereo
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f32(self.total_frames as f32 / self.sample_rate as f32))
    }
}

/// Effective gains for the mix after applying mute and solo.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MixLevels {
    vocal: f32,
    inst: f32,
    bgv: f32,
    original: f32,
}

/// A track is silent when muted, or when any other track is soloed and it isn't.
fn effective_level(volume: f32, muted: bool, soloed: bool, any_solo: bool) -> f32 {
    if muted || (any_solo && !soloed) {
        0.0
    } else {
        volume
    }
}

/// Decode an audio file to the mixer's format (interleaved 16-bit stereo, 44.1 kHz).
fn load_mix_pcm(path: &std::path::Path) -> Result<Vec<i16>, String> {
    let out = tool_command(Tool::Ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("Could not run ffmpeg: {}", e))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("unknown error").to_string();
        return Err(format!("ffmpeg could not read {}: {}", path.display(), why));
    }
    Ok(out.stdout.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

/// Render the whole mix offline through the same `DynamicMixer` the preview
/// plays, with a frozen copy of the levels and effect settings.
fn render_mix(tracks: MixTracks, levels: MixLevels, params: EffectParams) -> Vec<i16> {
    let gain = |v: f32| Arc::new(AtomicF32::new(v));
    let gains = MixGains {
        vocal: gain(levels.vocal),
        inst: gain(levels.inst),
        bgv: gain(levels.bgv),
        original: gain(levels.original),
    };
    DynamicMixer::new(tracks, gains, Arc::new(params), MIX_SAMPLE_RATE, 0).collect()
}

/// Stem paths in mixer order: new vocal, instrumental, BGV, original vocal.
type MixKey = [Option<PathBuf>; 4];

/// Last decoded set of stems, shared by preview, seeking and export.
type MixCache = Arc<Mutex<Option<(MixKey, MixTracks)>>>;

/// Decode the stems for `key`, reusing the cache when the stems are unchanged.
fn cached_mix_tracks(cache: &MixCache, key: &MixKey) -> Result<MixTracks, String> {
    if let Some((cached_key, tracks)) = &*cache.lock().unwrap() {
        if cached_key == key {
            return Ok(tracks.clone());
        }
    }
    let load = |p: &Option<PathBuf>| -> Result<Arc<Vec<i16>>, String> {
        Ok(Arc::new(match p {
            Some(p) => load_mix_pcm(p)?,
            None => Vec::new(),
        }))
    };
    let tracks = MixTracks { vocal: load(&key[0])?, inst: load(&key[1])?, bgv: load(&key[2])?, original: load(&key[3])? };
    *cache.lock().unwrap() = Some((key.clone(), tracks.clone()));
    Ok(tracks)
}

/// Write interleaved 16-bit PCM as a standard WAV file.
fn write_wav_16(path: &std::path::Path, samples: &[i16], sample_rate: u32, channels: u16) -> std::io::Result<()> {
    use std::io::Write;
    let data_len = u32::try_from(samples.len() * 2)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "audio too long for a WAV file"))?;
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * u32::from(channels) * 2).to_le_bytes())?;
    f.write_all(&(channels * 2).to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        f.write_all(&s.to_le_bytes())?;
    }
    f.flush()
}

/// Prefix of every per-run work folder VOKL creates. Cleanup only ever
/// touches folders with this prefix.
const RUN_DIR_PREFIX: &str = "vokl-run-";
/// Prefix of temporary export files in the work folder.
const EXPORT_TEMP_PREFIX: &str = "vokl-export-";

/// A name no other run or export uses: `<prefix><time>-<n>[.ext]`.
fn unique_name(prefix: &str, ext: Option<&str>) -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    match ext {
        Some(ext) => format!("{}{}-{}.{}", prefix, nanos, n, ext),
        None => format!("{}{}-{}", prefix, nanos, n),
    }
}

/// A fresh, empty working folder for one run (`vokl-run-<kind>-...`), so
/// output detection never confuses this run's files with a previous run's.
fn new_run_dir(work_dir: &std::path::Path, kind: &str) -> Result<PathBuf, String> {
    let dir = work_dir.join(unique_name(&format!("{}{}-", RUN_DIR_PREFIX, kind), None));
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create {}: {}", dir.display(), e))?;
    Ok(dir)
}

/// Is `path` a real (non-symlink) directory that VOKL created as a run folder?
fn is_run_dir(path: &std::path::Path) -> bool {
    let named = path.file_name().map(|n| n.to_string_lossy().starts_with(RUN_DIR_PREFIX)).unwrap_or(false);
    named && std::fs::symlink_metadata(path).map(|m| m.is_dir()).unwrap_or(false)
}

/// Delete one run folder. Refuses anything that is not a VOKL run folder.
fn remove_run_dir(path: &std::path::Path) {
    if is_run_dir(path) {
        let _ = std::fs::remove_dir_all(path);
    }
}

/// Remove leftovers of earlier sessions from the work folder: VOKL run
/// folders and temporary export files only. Anything else is left alone.
fn clean_work_dir(work_dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(work_dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if is_run_dir(&path) {
            remove_run_dir(&path);
        } else if name.starts_with(EXPORT_TEMP_PREFIX)
            && std::fs::symlink_metadata(&path).map(|m| m.is_file()).unwrap_or(false)
        {
            let _ = std::fs::remove_file(&path);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// THEME COLORS - VOKL: minimal, signage-inspired
// Warm paper-white light mode with muted accent colors
// ═══════════════════════════════════════════════════════════════════════════

mod theme {
    use super::Color32;

    // Core backgrounds - soft cream, easy on eyes
    pub const BG_PRIMARY: Color32 = Color32::from_rgb(240, 237, 232);     // Soft cream paper
    pub const BG_DARK: Color32 = Color32::from_rgb(235, 232, 227);        // Sidebar - slightly darker
    pub const BG_SECONDARY: Color32 = Color32::from_rgb(245, 242, 237);   // Cards - warm off-white
    pub const BG_ELEVATED: Color32 = Color32::from_rgb(238, 235, 230);    // Buttons
    pub const BG_HOVER: Color32 = Color32::from_rgb(230, 226, 220);       // Hover - warm gray
    pub const BG_RECESSED: Color32 = Color32::from_rgb(232, 229, 224);    // Input fields
       // Pressed states

    // Accent colors - muted charcoal with warm terracotta highlights
    pub const ACCENT: Color32 = Color32::from_rgb(80, 78, 76);            // Soft charcoal (60% opacity feel)
    pub const ACCENT_HOVER: Color32 = Color32::from_rgb(65, 63, 61);      // Slightly darker
    pub const ACCENT_SOFT: Color32 = Color32::from_rgb(232, 228, 222);    // Soft warm fill for selected

    // Waveform colors - muted, elegant
    pub const WAVEFORM_INST: Color32 = Color32::from_rgb(106, 115, 145);  // Muted indigo for instrumental
    pub const WAVEFORM_VOCAL: Color32 = Color32::from_rgb(180, 120, 100); // Terracotta for vocals
    pub const WAVEFORM_BGV: Color32 = Color32::from_rgb(140, 130, 120);   // Muted brown for BGV

    // Legacy waveform colors (for compatibility)
    pub const CORAL: Color32 = Color32::from_rgb(180, 120, 100);          // Terracotta
    pub const BLUE: Color32 = Color32::from_rgb(106, 115, 145);           // Muted indigo
    pub const GREEN: Color32 = Color32::from_rgb(120, 140, 120);          // Sage
         // Warm ochre

    // Status colors - softened
    pub const SUCCESS: Color32 = Color32::from_rgb(100, 140, 100);        // Soft sage green
    pub const ERROR: Color32 = Color32::from_rgb(180, 100, 100);          // Soft dusty red

    // Text - charcoal grays on light background
    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(50, 50, 50);      // Main text - charcoal
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(100, 100, 100); // Secondary - gray
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(150, 148, 145);     // Muted - warm gray
    pub const TEXT_LABEL: Color32 = Color32::from_rgb(80, 80, 80);        // Labels - dark gray
    pub const TEXT_ON_ACCENT: Color32 = Color32::from_rgb(255, 255, 255); // White text on dark buttons

    // Borders - hairline warm gray (0.5px feel)
    pub const BORDER: Color32 = Color32::from_rgb(218, 214, 208);         // Warm gray hairline
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(225, 221, 215);  // Subtle
    pub const BORDER_STRONG: Color32 = Color32::from_rgb(200, 196, 190);  // More visible

    // Waveform display
    pub const WAVEFORM: Color32 = Color32::from_rgb(106, 115, 145);       // Default waveform color
    pub const WAVEFORM_BG: Color32 = Color32::from_rgb(235, 232, 227);    // Soft cream background
    pub const PLAYHEAD: Color32 = Color32::from_rgb(50, 50, 50);          // Charcoal playhead - ink line

   // Soft shadow
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_title("")
            .with_fullsize_content_view(true)
            .with_titlebar_shown(false),
        ..Default::default()
    };

    eframe::run_native(
        "",
        options,
        Box::new(|cc| {
            // Configure LIGHT mode visuals - VOKL minimal theme
            let mut visuals = egui::Visuals::light();
            visuals.window_fill = theme::BG_PRIMARY;
            visuals.panel_fill = theme::BG_PRIMARY;
            visuals.extreme_bg_color = theme::BG_RECESSED;
            visuals.faint_bg_color = theme::BG_SECONDARY;

            // Clean, minimal widget styling - Japanese aesthetics
            visuals.widgets.noninteractive.bg_fill = theme::BG_SECONDARY;
            visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_SECONDARY);
            visuals.widgets.noninteractive.rounding = Rounding::same(4.0);  // Subtle rounding
            visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, theme::BORDER_SUBTLE);

            visuals.widgets.inactive.bg_fill = theme::BG_ELEVATED;
            visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.widgets.inactive.rounding = Rounding::same(4.0);
            visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, theme::BORDER);

            visuals.widgets.hovered.bg_fill = theme::BG_HOVER;
            visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.widgets.hovered.rounding = Rounding::same(4.0);
            visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, theme::BORDER_STRONG);

            visuals.widgets.active.bg_fill = theme::ACCENT;
            visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_ON_ACCENT);
            visuals.widgets.active.rounding = Rounding::same(4.0);

            visuals.selection.bg_fill = theme::ACCENT_SOFT;
            visuals.selection.stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY);

            // Very subtle shadow for depth
            visuals.window_shadow = egui::epaint::Shadow {
                offset: Vec2::new(0.0, 1.0),
                blur: 4.0,
                spread: 0.0,
                color: Color32::from_rgba_unmultiplied(0, 0, 0, 10),
            };

            cc.egui_ctx.set_visuals(visuals);

            // Set default font sizes and spacing - generous whitespace
            let mut style = (*cc.egui_ctx.style()).clone();
            style.spacing.item_spacing = Vec2::new(12.0, 10.0);
            style.spacing.button_padding = Vec2::new(16.0, 10.0);
            style.spacing.window_margin = egui::Margin::same(24.0);
            cc.egui_ctx.set_style(style);

            Ok(Box::new(RvcApp::new()))
        }),
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// APP STATE
// ═══════════════════════════════════════════════════════════════════════════

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    AICover,
    Separate,
    Convert,
    Combine,
    Settings,
}

/// Which tab a run folder belongs to (index into `RvcApp::run_dirs`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum RunSlot {
    Cover = 0,
    Separate = 1,
    Convert = 2,
    Combine = 3,
}

/// One Click output style.
#[derive(PartialEq, Clone, Copy, Debug)]
enum CoverStyle {
    /// Convert the full vocal (backing vocals included, converted too).
    Simple,
    /// Convert the lead vocal; keep the original backing vocals as a stem.
    Full,
    /// Convert the lead vocal; no backing vocals at all.
    NoBgv,
}

#[derive(PartialEq, Clone, Copy)]
enum SeparationMode {
    VocalInstrumental,
    LeadBgv,
    LeadFromAll,
}

impl SeparationMode {
    fn label(&self) -> &str {
        match self {
            SeparationMode::VocalInstrumental => "Vocal / Instrumental",
            SeparationMode::LeadBgv => "Lead Vocal / Background Vocals",
            SeparationMode::LeadFromAll => "Lead Vocal / (Instrumental + BGV)",
        }
    }
    
    fn description(&self) -> &str {
        match self {
            SeparationMode::VocalInstrumental => "Separate vocals from the instrumental track",
            SeparationMode::LeadBgv => "Separate lead vocals from background/harmony vocals",
            SeparationMode::LeadFromAll => "Separates lead vocal, background vocals, and instrumental into 3 stems",
        }
    }
}

#[derive(Clone)]
struct OutputFile {
    label: String,
    path: PathBuf,
    waveform: Vec<f32>, // Downsampled waveform for display
    duration: f32,
}

struct RvcApp {
    tab: Tab,

    // App directories, persisted settings, and resolved external tools
    paths: config::AppPaths,
    temp_dir: PathBuf,
    home: PathBuf,
    settings: config::Settings,
    search_dirs: config::SearchDirs,
    env: config::Environment,
    /// Shown once in the Settings tab (migration results, settings warnings).
    startup_notices: Vec<String>,
    /// Re-detect tools when the window regains focus (e.g. after setup.sh ran).
    window_focused: bool,

    // UVR Separation
    sep_input_path: String,
    sep_mode: SeparationMode,
    sep_quality: String,
    song_title: String,  // Clean song title from input file

    // Paths for auto-populating Combine tab (shared with threads)
    last_instrumental_path: Arc<Mutex<String>>,
    last_bgv_path: Arc<Mutex<String>>,

    // RVC Conversion
    rvc_input_path: String,
    rvc_output_path: String,

    // RVC Parameters
    pitch: i32,
    index_rate: f32,
    volume_envelope: f32,
    protect: f32,
    clean_audio: bool,
    clean_strength: f32,
    f0_method: String,
    
    // Status & Progress
    status: Arc<Mutex<String>>,
    is_processing: Arc<Mutex<bool>>,
    progress_stage: Arc<Mutex<String>>,
    progress_detail: Arc<Mutex<String>>,
    progress_percent: Arc<Mutex<f32>>,
    process_start_time: Arc<Mutex<Option<Instant>>>,
    
    // Output files with waveforms
    separated_files: Arc<Mutex<Vec<OutputFile>>>,
    converted_file: Arc<Mutex<Option<OutputFile>>>,
    combined_file: Arc<Mutex<Option<OutputFile>>>,
    
    // Audio playback
    /// `None` when the Mac has no usable audio output; playback is then
    /// disabled with a message instead of crashing (exports still work).
    _stream: Option<OutputStream>,
    stream_handle: Option<OutputStreamHandle>,
    playback_sink: Option<Sink>,
    playing_file: Option<usize>,
    playback_start: Option<Instant>,
    playback_offset: f32,
    seek_position: f32,  // Position to resume from when paused
    is_paused: bool,

    // Combine tab
    combine_vocal_path: String,
    combine_instrumental_path: String,
    combine_bgv_path: String,
    combine_output_path: String,
    combine_vocal_vol: f32,
    combine_instrumental_vol: f32,
    combine_bgv_vol: f32,

    // AI Cover tab (all-in-one)
    cover_input_path: String,
    cover_input_waveform: Vec<f32>,
    cover_input_duration: f32,
    cover_input_playing: bool,
    cover_input_sink: Option<Sink>,
    cover_input_play_start: Option<Instant>,
    cover_input_seek_pos: f32,
    // Output mode selections (multi-select)
    cover_out_simple: bool,   // Full vocal + BGV
    cover_out_full: bool,     // Lead only + BGV
    cover_out_no_bgv: bool,   // Lead vocal only, no BGV

    // Cover mixing stage - stems ready for balancing before export
    cover_mixing_ready: Arc<Mutex<bool>>,
    cover_stem_vocal: Arc<Mutex<Option<PathBuf>>>,           // New (converted) vocal
    cover_stem_original_vocal: Arc<Mutex<Option<PathBuf>>>,  // Original vocal before conversion
    cover_stem_instrumental: Arc<Mutex<Option<PathBuf>>>,
    cover_stem_bgv: Arc<Mutex<Option<PathBuf>>>,
    cover_vocal_vol: f32,
    cover_original_vocal_vol: f32,
    cover_instrumental_vol: f32,
    cover_bgv_vol: f32,
    // Waveforms for stems
    cover_stem_vocal_waveform: Arc<Mutex<Vec<f32>>>,
    cover_stem_original_vocal_waveform: Arc<Mutex<Vec<f32>>>,
    cover_stem_instrumental_waveform: Arc<Mutex<Vec<f32>>>,
    cover_stem_bgv_waveform: Arc<Mutex<Vec<f32>>>,
    cover_stem_duration: Arc<Mutex<f32>>,  // Duration of stems for playhead

    // Mix preview - single sink with dynamic mixer
    mix_preview_sink: Option<Sink>,
    /// Decoded stems for the mixer (see `cached_mix_tracks`).
    mix_pcm_cache: MixCache,
    /// Each tab's current run folder (see `begin_run`).
    run_dirs: [Option<PathBuf>; 4],
    mix_preview_vocal_vol: Arc<AtomicF32>,
    mix_preview_original_vocal_vol: Arc<AtomicF32>,
    mix_preview_inst_vol: Arc<AtomicF32>,
    mix_preview_bgv_vol: Arc<AtomicF32>,
    is_mix_previewing: bool,
    mix_preview_start: Option<Instant>,
    mix_preview_seek_pos: f32,  // Current position when paused/seeking

    // Mute/Solo state for mixing
    cover_vocal_mute: bool,
    cover_vocal_solo: bool,
    cover_original_vocal_mute: bool,  // Original vocal muted by default
    cover_original_vocal_solo: bool,
    cover_inst_mute: bool,
    cover_inst_solo: bool,
    cover_bgv_mute: bool,
    cover_bgv_solo: bool,

    // Effect presets and wet/dry (UI state)
    gate_enabled: bool,  // Gate on/off switch
    gate_threshold_db: f32,  // Noise gate threshold in dB
    drive_enabled: bool,  // Drive on/off switch
    input_gain_db: f32,  // Input gain in dB before compressor
    comp_preset: CompressorPreset,
    eq_preset: EqPreset,
    reverb_preset: ReverbPreset,
    reverb_wet: f32,
    delay_preset: DelayPreset,
    delay_wet: f32,

    // Shared effect parameters for real-time control
    effect_params: Arc<EffectParams>,

    // Confirmation dialog state
    show_start_new_confirm: bool,

    // UI state
    sidebar_open: bool,
    sidebar_width: f32,  // For animation
    show_advanced: bool,  // Collapsible advanced settings in Convert tab
}

impl RvcApp {
    fn new() -> Self {
        let home = dirs::home_dir().unwrap_or_default();
        let mut startup_notices = Vec::new();

        // Data directory: ~/Library/Application Support/VOKL (or $VOKL_HOME).
        let (data_dir, is_default_dir) = config::resolve_data_dir(std::env::var_os(config::DATA_DIR_ENV), &home);
        if is_default_dir {
            for outcome in config::migrate_legacy_data(&config::legacy_data_dirs(&home), &data_dir) {
                let note = match outcome {
                    config::MigrationOutcome::Moved { from } => format!("Moved app data from {} to {}", from.display(), data_dir.display()),
                    config::MigrationOutcome::Merged { from, moved } => format!("Merged {} item(s) of app data from {}", moved, from.display()),
                    config::MigrationOutcome::Failed { from, error } => format!("Could not fully migrate app data from {}: {}", from.display(), error),
                };
                eprintln!("[vokl] {}", note);
                startup_notices.push(note);
            }
        }
        let paths = config::AppPaths::new(data_dir);
        let (settings, warning) = config::Settings::load(&paths.settings_file);
        if let Some(w) = warning {
            eprintln!("[vokl] {}", w);
            startup_notices.push(w);
        }
        let search_dirs = config::SearchDirs::from_system(&paths, std::env::var_os("PATH"), &home);
        let env = config::Environment::detect(&settings, &paths, &search_dirs, &home);
        publish_tool_paths(&env);
        eprintln!("[vokl] data dir: {}\n{}", paths.data_dir.display(), env.summary(&settings));

        let temp_dir = paths.temp_dir.clone();
        let combine_default = temp_dir.join("combined_mix.wav").to_string_lossy().to_string();

        // Create app directories (the output folder is created on first export)
        let _ = std::fs::create_dir_all(&paths.data_dir);
        let _ = std::fs::create_dir_all(&temp_dir);

        // Remove run folders and export temp files left by earlier sessions
        clean_work_dir(&temp_dir);

        let (stream, stream_handle) = match OutputStream::try_default() {
            Ok((stream, handle)) => (Some(stream), Some(handle)),
            Err(e) => {
                let note = format!("No audio output device available ({}). Playback is disabled; exports still work.", e);
                eprintln!("[vokl] {}", note);
                startup_notices.push(note);
                (None, None)
            }
        };

        // First run (or a broken setup): open on Settings, where the missing
        // pieces are listed with fixes. Otherwise start on One Click.
        let initial_tab = if env.cover_blocker(&settings).is_some() { Tab::Settings } else { Tab::AICover };

        Self {
            tab: initial_tab,

            paths,
            temp_dir,
            home,
            settings,
            search_dirs,
            env,
            startup_notices,
            window_focused: true,

            sep_input_path: String::new(),
            sep_mode: SeparationMode::VocalInstrumental,
            sep_quality: "best".to_string(),
            song_title: String::new(),
            last_instrumental_path: Arc::new(Mutex::new(String::new())),
            last_bgv_path: Arc::new(Mutex::new(String::new())),

            rvc_input_path: String::new(),
            rvc_output_path: String::new(),

            pitch: 0,
            index_rate: 0.4,  // Balanced preset default
            volume_envelope: 0.25,
            protect: 0.5,  // 0.5 = protection off (RVC semantics); lower values protect consonants/breaths
            clean_audio: true,
            clean_strength: 0.5,
            f0_method: "rmvpe".to_string(),
            
            status: Arc::new(Mutex::new(String::new())),
            is_processing: Arc::new(Mutex::new(false)),
            progress_stage: Arc::new(Mutex::new(String::new())),
            progress_detail: Arc::new(Mutex::new(String::new())),
            progress_percent: Arc::new(Mutex::new(0.0)),
            process_start_time: Arc::new(Mutex::new(None)),
            
            separated_files: Arc::new(Mutex::new(Vec::new())),
            converted_file: Arc::new(Mutex::new(None)),
            combined_file: Arc::new(Mutex::new(None)),

            _stream: stream,
            stream_handle,
            playback_sink: None,
            playing_file: None,
            playback_start: None,
            playback_offset: 0.0,
            seek_position: 0.0,
            is_paused: false,

            // Combine defaults
            combine_vocal_path: String::new(),
            combine_instrumental_path: String::new(),
            combine_bgv_path: String::new(),
            combine_output_path: combine_default,
            combine_vocal_vol: 1.0,
            combine_instrumental_vol: 1.0,
            combine_bgv_vol: 0.5,

            // AI Cover defaults
            cover_input_path: String::new(),
            cover_input_waveform: Vec::new(),
            cover_input_duration: 0.0,
            cover_input_playing: false,
            cover_input_sink: None,
            cover_input_play_start: None,
            cover_input_seek_pos: 0.0,
            cover_out_simple: true,   // Default: Simple selected
            cover_out_full: false,
            cover_out_no_bgv: false,

            cover_mixing_ready: Arc::new(Mutex::new(false)),
            cover_stem_vocal: Arc::new(Mutex::new(None)),
            cover_stem_original_vocal: Arc::new(Mutex::new(None)),
            cover_stem_instrumental: Arc::new(Mutex::new(None)),
            cover_stem_bgv: Arc::new(Mutex::new(None)),
            cover_vocal_vol: 1.0,  // 0 dB
            cover_original_vocal_vol: 1.0,  // 0 dB
            cover_instrumental_vol: 1.0,  // 0 dB
            cover_bgv_vol: 1.0,  // 0 dB
            cover_stem_vocal_waveform: Arc::new(Mutex::new(Vec::new())),
            cover_stem_original_vocal_waveform: Arc::new(Mutex::new(Vec::new())),
            cover_stem_instrumental_waveform: Arc::new(Mutex::new(Vec::new())),
            cover_stem_bgv_waveform: Arc::new(Mutex::new(Vec::new())),
            cover_stem_duration: Arc::new(Mutex::new(0.0)),

            mix_preview_sink: None,
            mix_pcm_cache: Arc::new(Mutex::new(None)),
            run_dirs: [None, None, None, None],
            mix_preview_vocal_vol: Arc::new(AtomicF32::new(1.0)),
            mix_preview_original_vocal_vol: Arc::new(AtomicF32::new(0.0)),  // Muted by default
            mix_preview_inst_vol: Arc::new(AtomicF32::new(1.0)),
            mix_preview_bgv_vol: Arc::new(AtomicF32::new(1.0)),
            is_mix_previewing: false,
            mix_preview_start: None,
            mix_preview_seek_pos: 0.0,

            cover_vocal_mute: false,
            cover_vocal_solo: false,
            cover_original_vocal_mute: true,  // Muted by default
            cover_original_vocal_solo: false,
            cover_inst_mute: false,
            cover_inst_solo: false,
            cover_bgv_mute: false,
            cover_bgv_solo: false,
            // Great vocal preset defaults
            gate_enabled: true,
            gate_threshold_db: -40.0,  // Light gate to remove noise
            drive_enabled: true,
            input_gain_db: 3.0,  // Slight warmth/presence boost
            comp_preset: CompressorPreset::Vocal,  // Natural vocal compression
            eq_preset: EqPreset::VocalPresence,  // Presence boost
            reverb_preset: ReverbPreset::Plate,  // Classic vocal reverb
            reverb_wet: 0.20,  // Subtle - 20%
            delay_preset: DelayPreset::Slap,  // Short slap delay
            delay_wet: 0.10,  // Very subtle - 10%
            effect_params: Arc::new(EffectParams::new()),

            show_start_new_confirm: false,

            sidebar_open: true,
            sidebar_width: 200.0,
            show_advanced: false,
        }
    }
    
    // ───────────────────────────────────────────────────────────────────────
    // Settings + dependency helpers
    // ───────────────────────────────────────────────────────────────────────

    /// Re-detect every external tool (cheap: a handful of stat calls).
    fn refresh_env(&mut self) {
        self.env = config::Environment::detect(&self.settings, &self.paths, &self.search_dirs, &self.home);
        publish_tool_paths(&self.env);
    }

    /// Persist settings and re-detect tools. Errors go to the status bar.
    fn save_settings(&mut self) {
        if let Err(e) = self.settings.save(&self.paths.settings_file) {
            *self.status.lock().unwrap() = format!("Error: could not save settings: {}", e);
        }
        self.refresh_env();
    }

    /// The output folder from Settings, created on first use. Every export and
    /// save dialog starts here.
    fn output_dir_for_dialogs(&self) -> PathBuf {
        let dir = self.env.output_dir.clone();
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    /// A playback sink, or `None` (with a status message) if there is no audio device.
    fn new_sink(&self) -> Option<Sink> {
        let made = self.stream_handle.as_ref().map(Sink::try_new);
        match made {
            Some(Ok(sink)) => Some(sink),
            Some(Err(e)) => {
                *self.status.lock().unwrap() = format!("Error: could not start playback: {}", e);
                None
            }
            None => {
                *self.status.lock().unwrap() =
                    "Error: no audio output device, so playback is unavailable. Exports still work.".to_string();
                None
            }
        }
    }

    /// Display name of the selected voice model ("voice" if none).
    fn voice_model_name(&self) -> String {
        self.settings.voice_model().display_name().unwrap_or_else(|| "voice".to_string())
    }

    /// Text for the voice model buttons on the One Click and Convert tabs.
    fn voice_model_button_label(&self) -> String {
        self.settings
            .voice_model()
            .display_name()
            .unwrap_or_else(|| "Choose a voice model (.pth or .onnx)".to_string())
    }

    /// Open a file dialog and store the chosen voice model. Must be called
    /// outside nested egui closures (rfd panics inside them on macOS).
    fn choose_voice_model(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("Voice model", &["pth", "onnx"]);
        if let Some(dir) = self.settings.voice_model().onnx.or(self.settings.voice_model().pth).and_then(|p| p.parent().map(PathBuf::from)) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.settings.set_voice_model(&path);
            self.save_settings();
        }
    }

    /// Resolve everything a conversion needs, or explain what is missing.
    fn conversion_job(&self) -> Result<ConversionJob, String> {
        if let Some(reason) = self.env.conversion_blocker(&self.settings) {
            return Err(reason);
        }
        let vm = self.settings.voice_model();
        let missing = || "internal: dependency vanished after check".to_string();
        let engine = match self.settings.engine {
            config::Engine::RvcFast => EngineCommand::Fast {
                exe: self.env.rvc_fast.path().ok_or_else(missing)?.to_path_buf(),
                model: vm.onnx.clone().ok_or_else(missing)?,
                rmvpe: self.env.rmvpe.path().ok_or_else(missing)?.to_path_buf(),
                contentvec: self.env.contentvec.path().ok_or_else(missing)?.to_path_buf(),
            },
            config::Engine::RvcCli => EngineCommand::Cli {
                dir: self.env.rvc_cli.path().ok_or_else(missing)?.to_path_buf(),
                pth: vm.pth.clone().ok_or_else(missing)?,
            },
        };
        Ok(ConversionJob {
            engine,
            index: vm.index.filter(|p| p.is_file()),
            pitch: self.pitch,
            f0_method: self.f0_method.clone(),
            index_rate: self.index_rate,
            volume_envelope: self.volume_envelope,
            protect: self.protect,
            clean_audio: self.clean_audio,
            clean_strength: self.clean_strength,
            child_path: self.env.child_path.clone(),
        })
    }

    fn play_file_at(&mut self, index: usize, start_time: f32) {
        // Get the file path based on index:
        // 0-999: separated files
        // 1000: converted file
        // 2000: combined file
        // 4000: cover stem vocal (mixing)
        // 4001: cover stem instrumental (mixing)
        // 4002: cover stem bgv (mixing)
        let file_path = if index == 1000 {
            self.converted_file.lock().unwrap().as_ref().map(|f| f.path.clone())
        } else if index == 2000 {
            self.combined_file.lock().unwrap().as_ref().map(|f| f.path.clone())
        } else if index == 4000 {
            self.cover_stem_vocal.lock().unwrap().clone()
        } else if index == 4001 {
            self.cover_stem_instrumental.lock().unwrap().clone()
        } else if index == 4002 {
            self.cover_stem_bgv.lock().unwrap().clone()
        } else {
            let files = self.separated_files.lock().unwrap();
            files.get(index).map(|f| f.path.clone())
        };

        if let Some(path) = file_path {
            // Stop current playback
            if let Some(sink) = self.playback_sink.take() {
                sink.stop();
            }

            // Use ffmpeg to extract audio starting at the seek position
            // rodio doesn't support seeking, so we pipe through ffmpeg
            let start_secs = start_time.max(0.0);

            if let Ok(output) = tool_command(Tool::Ffmpeg)
                .args(["-ss", &format!("{:.3}", start_secs)])
                .args(["-i"])
                .arg(&path)
                .args(["-f", "wav", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", "-"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .output()
            {
                if let Ok(source) = rodio::Decoder::new(std::io::Cursor::new(output.stdout)) {
                    let sink = self.new_sink();
                    if let Some(ref s) = sink {
                        s.append(source);
                        s.play();
                    }
                    self.playback_sink = sink;
                    self.playing_file = Some(index);
                    self.playback_start = Some(Instant::now());
                    self.playback_offset = start_secs;
                    self.seek_position = start_secs;
                    self.is_paused = false;
                }
            }
        }
    }

    fn pause_playback(&mut self) {
        if let Some(sink) = self.playback_sink.take() {
            // Save current position before stopping
            self.seek_position = self.get_playback_position();
            sink.stop();
        }
        self.is_paused = true;
        self.playback_start = None;
    }

    fn stop_playback(&mut self) {
        if let Some(sink) = self.playback_sink.take() {
            sink.stop();
        }
        self.playing_file = None;
        self.playback_start = None;
        self.seek_position = 0.0;
        self.is_paused = false;
    }

    fn seek_to(&mut self, index: usize, time: f32) {
        // Seek while playing - restart playback at new position
        self.play_file_at(index, time);
    }

    fn set_seek_position(&mut self, index: usize, time: f32) {
        // Set position without starting playback
        self.playing_file = Some(index);
        self.seek_position = time;
        self.is_paused = true;
    }

    fn get_playback_position(&self) -> f32 {
        if let Some(start) = self.playback_start {
            self.playback_offset + start.elapsed().as_secs_f32()
        } else {
            self.seek_position
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // MIX PREVIEW - Real-time mixing with volume control
    // ═══════════════════════════════════════════════════════════════════════════

    fn start_mix_preview(&mut self) {
        // Start from the saved seek position
        self.start_mix_preview_at(self.mix_preview_seek_pos);
    }

    fn start_mix_preview_at(&mut self, start_time: f32) {
        // Stop any existing playback first
        self.stop_playback();
        self.stop_mix_preview();

        let Some(key) = self.mix_key() else {
            return;
        };
        let start_secs = start_time.max(0.0);
        let start_frame = (start_secs * MIX_SAMPLE_RATE as f32) as usize;

        // Decoded once per set of stems (pre-filled when the cover finishes),
        // so play and seek don't re-run ffmpeg.
        let tracks = match cached_mix_tracks(&self.mix_pcm_cache, &key) {
            Ok(tracks) if !tracks.is_empty() => tracks,
            Ok(_) => return,
            Err(e) => {
                *self.status.lock().unwrap() = format!("Error: {}", e);
                return;
            }
        };

        // Set initial volumes and effects based on current state
        self.update_mix_volumes();
        self.update_effect_params();

        let gains = MixGains {
            vocal: self.mix_preview_vocal_vol.clone(),
            inst: self.mix_preview_inst_vol.clone(),
            bgv: self.mix_preview_bgv_vol.clone(),
            original: self.mix_preview_original_vocal_vol.clone(),
        };
        let mixer = DynamicMixer::new(tracks, gains, self.effect_params.clone(), MIX_SAMPLE_RATE, start_frame);

        if let Some(sink) = self.new_sink() {
            sink.append(mixer);
            sink.play();

            self.mix_preview_sink = Some(sink);
            self.is_mix_previewing = true;
            self.mix_preview_start = Some(Instant::now() - std::time::Duration::from_secs_f32(start_secs));
        }
    }

    fn stop_mix_preview(&mut self) {
        // Save the current position before stopping
        if self.is_mix_previewing {
            self.mix_preview_seek_pos = self.get_mix_preview_position();
        }

        if let Some(sink) = self.mix_preview_sink.take() {
            sink.stop();
        }
        self.is_mix_previewing = false;
        self.mix_preview_start = None;
    }

    /// Files the UI still shows or will read, except the given tab's own
    /// results (which that tab's new run replaces).
    fn paths_in_use(&self, except: RunSlot) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = [
            &self.rvc_input_path,
            &self.sep_input_path,
            &self.cover_input_path,
            &self.combine_vocal_path,
            &self.combine_instrumental_path,
            &self.combine_bgv_path,
        ]
        .iter()
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .collect();
        if except != RunSlot::Cover {
            paths.extend(self.mix_key().into_iter().flatten().flatten());
        }
        if except != RunSlot::Separate {
            paths.extend(self.separated_files.lock().unwrap().iter().map(|f| f.path.clone()));
        }
        if except != RunSlot::Convert {
            paths.extend(self.converted_file.lock().unwrap().as_ref().map(|f| f.path.clone()));
            paths.push(PathBuf::from(&self.rvc_output_path));
        }
        if except != RunSlot::Combine {
            paths.extend(self.combined_file.lock().unwrap().as_ref().map(|f| f.path.clone()));
            paths.push(PathBuf::from(&self.combine_output_path));
        }
        paths
    }

    /// Delete a tab's run folder unless another tab still uses a file in it
    /// (then it is removed at the next launch instead).
    fn retire_run_dir(&mut self, slot: RunSlot) {
        if let Some(old) = self.run_dirs[slot as usize].take() {
            if !self.paths_in_use(slot).iter().any(|p| p.starts_with(&old)) {
                remove_run_dir(&old);
            }
        }
    }

    /// Start a new run for one tab: prune its previous run folder and create a
    /// fresh one, so finished runs don't pile up within a session.
    fn begin_run(&mut self, slot: RunSlot, kind: &str) -> Result<PathBuf, String> {
        self.retire_run_dir(slot);
        let dir = new_run_dir(&self.temp_dir, kind)?;
        self.run_dirs[slot as usize] = Some(dir.clone());
        Ok(dir)
    }

    /// The current One Click stems, if the mixer has a vocal and an instrumental.
    fn mix_key(&self) -> Option<MixKey> {
        let key: MixKey = [
            self.cover_stem_vocal.lock().unwrap().clone(),
            self.cover_stem_instrumental.lock().unwrap().clone(),
            self.cover_stem_bgv.lock().unwrap().clone(),
            self.cover_stem_original_vocal.lock().unwrap().clone(),
        ];
        (key[0].is_some() && key[1].is_some()).then_some(key)
    }

    /// Effective levels after mute/solo: what the preview plays and the export renders.
    fn mix_levels(&self) -> MixLevels {
        let any_solo = self.cover_vocal_solo || self.cover_inst_solo || self.cover_bgv_solo || self.cover_original_vocal_solo;
        MixLevels {
            vocal: effective_level(self.cover_vocal_vol, self.cover_vocal_mute, self.cover_vocal_solo, any_solo),
            inst: effective_level(self.cover_instrumental_vol, self.cover_inst_mute, self.cover_inst_solo, any_solo),
            bgv: effective_level(self.cover_bgv_vol, self.cover_bgv_mute, self.cover_bgv_solo, any_solo),
            original: effective_level(
                self.cover_original_vocal_vol,
                self.cover_original_vocal_mute,
                self.cover_original_vocal_solo,
                any_solo,
            ),
        }
    }

    fn update_mix_volumes(&mut self) {
        // Atomic volumes: changes take effect immediately in the playing mixer
        let levels = self.mix_levels();
        self.mix_preview_vocal_vol.store(levels.vocal);
        self.mix_preview_inst_vol.store(levels.inst);
        self.mix_preview_bgv_vol.store(levels.bgv);
        self.mix_preview_original_vocal_vol.store(levels.original);
    }

    fn update_effect_params(&mut self) {
        // Update gate params
        self.effect_params.gate_threshold.store(self.gate_threshold_db);
        self.effect_params.gate_attack.store(1.0);   // Fast attack
        self.effect_params.gate_release.store(50.0); // Medium release

        // Update input gain
        self.effect_params.input_gain.store(self.input_gain_db);

        // Update compressor params from preset
        let (threshold, ratio, attack, release) = self.comp_preset.params();
        self.effect_params.comp_threshold.store(threshold);
        self.effect_params.comp_ratio.store(ratio);
        self.effect_params.comp_attack.store(attack);
        self.effect_params.comp_release.store(release);

        // Update EQ params from preset
        let (low_gain, mid_gain, high_gain) = self.eq_preset.params();
        self.effect_params.eq_low_gain.store(low_gain);
        self.effect_params.eq_mid_gain.store(mid_gain);
        self.effect_params.eq_high_gain.store(high_gain);

        // Update reverb params from preset + wet knob
        let (room_size, damping, _default_wet) = self.reverb_preset.params();
        self.effect_params.reverb_size.store(room_size);
        self.effect_params.reverb_damping.store(damping);
        self.effect_params.reverb_wet.store(self.reverb_wet);

        // Update delay params from preset + wet knob
        let (delay_ms, feedback, _default_wet) = self.delay_preset.params();
        self.effect_params.delay_time_ms.store(delay_ms);
        self.effect_params.delay_feedback.store(feedback);
        self.effect_params.delay_wet.store(self.delay_wet);
    }

    fn get_mix_preview_position(&self) -> f32 {
        if self.is_mix_previewing {
            if let Some(start) = self.mix_preview_start {
                return start.elapsed().as_secs_f32();
            }
        }
        // When not playing, return the seek position
        self.mix_preview_seek_pos
    }

    fn set_mix_preview_seek_pos(&mut self, pos: f32) {
        self.mix_preview_seek_pos = pos;
        // If currently playing, seek to the new position
        if self.is_mix_previewing {
            self.start_mix_preview_at(pos);
        }
    }

    fn is_mix_preview_finished(&self) -> bool {
        // Check if the sink has finished playing
        if self.is_mix_previewing {
            if let Some(ref sink) = self.mix_preview_sink {
                return sink.empty();
            }
        }
        false
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// WAVEFORM LOADING
// ═══════════════════════════════════════════════════════════════════════════

fn load_waveform(path: &PathBuf) -> (Vec<f32>, f32) {
    // Use ffmpeg to get raw PCM and downsample for display
    let output = tool_command(Tool::Ffprobe)
        .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1"])
        .arg(path)
        .output();
    
    let duration = output.ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(0.0);
    
    // Get downsampled waveform (1000 samples for display)
    let output = tool_command(Tool::Ffmpeg)
        .args(["-i"])
        .arg(path)
        .args(["-ac", "1", "-ar", "1000", "-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output();
    
    let waveform = output.ok()
        .map(|o| {
            o.stdout.chunks(4)
                .filter_map(|chunk| {
                    if chunk.len() == 4 {
                        Some(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    
    (waveform, duration)
}

fn load_waveform_sync(path: &str) -> (Vec<f32>, f32) {
    load_waveform(&PathBuf::from(path))
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN UI
// ═══════════════════════════════════════════════════════════════════════════

impl eframe::App for RvcApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let focused = ctx.input(|i| i.focused);
        if focused && !self.window_focused {
            self.refresh_env();
        }
        self.window_focused = focused;

        // Handle drag and drop
        ctx.input(|i| {
            if !i.raw.dropped_files.is_empty() {
                if let Some(path) = i.raw.dropped_files[0].path.as_ref() {
                    let path_str = path.to_string_lossy().to_string();
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if ["wav", "mp3", "flac", "ogg", "m4a"].contains(&ext.to_lowercase().as_str()) {
                        match self.tab {
                            Tab::AICover => {
                                self.cover_input_path = path_str;
                            }
                            Tab::Separate => {
                                self.sep_input_path = path_str;
                            }
                            Tab::Convert => {
                                self.rvc_input_path = path_str.clone();
                                let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                                self.rvc_output_path = format!("{}/{}_converted.wav", self.temp_dir.display(), stem);
                            }
                            Tab::Settings => {}
                            Tab::Combine => {
                                // Fill first empty slot
                                if self.combine_vocal_path.is_empty() {
                                    self.combine_vocal_path = path_str;
                                } else if self.combine_instrumental_path.is_empty() {
                                    self.combine_instrumental_path = path_str;
                                } else if self.combine_bgv_path.is_empty() {
                                    self.combine_bgv_path = path_str;
                                } else {
                                    // All filled, replace vocal
                                    self.combine_vocal_path = path_str;
                                }
                            }
                        }
                    }
                }
            }
        });

        // Handle spacebar for play/pause
        let space_pressed = ctx.input(|i| i.key_pressed(egui::Key::Space));
        if space_pressed {
            if let Some(idx) = self.playing_file {
                if self.is_paused {
                    // Resume playback
                    self.play_file_at(idx, self.seek_position);
                } else {
                    // Pause playback
                    self.pause_playback();
                }
            }
        }

        let is_hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());

        // Animate sidebar width with smooth easing
        let target_width = if self.sidebar_open { 180.0 } else { 0.0 };
        let diff = target_width - self.sidebar_width;
        if diff.abs() > 0.5 {
            self.sidebar_width += diff * 0.15;
            ctx.request_repaint();
        } else {
            self.sidebar_width = target_width;
        }

        // ═══════════════════════════════════════════════════════════════════════
        // LEFT SIDEBAR - VOKL minimal navigation
        // Light gray, clean typography, subtle warm gray active states
        // ═══════════════════════════════════════════════════════════════════════
        if self.sidebar_width > 5.0 {
            egui::SidePanel::left("sidebar")
                .exact_width(self.sidebar_width)
                .frame(egui::Frame::none()
                    .fill(theme::BG_DARK)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin { left: 24.0, right: 24.0, top: 48.0, bottom: 24.0 }))
                .show(ctx, |ui| {
                    ui.set_clip_rect(ui.available_rect_before_wrap());

                    // Make titlebar area draggable
                    let drag_rect = egui::Rect::from_min_size(
                        ui.min_rect().min,
                        Vec2::new(ui.available_width(), 40.0)
                    );
                    let drag_response = ui.interact(drag_rect, ui.id().with("sidebar_drag"), egui::Sense::drag());
                    if drag_response.dragged() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }

                    // VOKL logo - thin weight, tracked out, charcoal
                    ui.label(RichText::new("V O K L")
                        .font(FontId::new(18.0, FontFamily::Proportional))
                        .color(theme::TEXT_PRIMARY));

                    ui.add_space(40.0);

                    // Section label - very light, recedes
                    ui.label(RichText::new("WORKFLOW")
                        .font(FontId::new(9.0, FontFamily::Proportional))
                        .color(Color32::from_rgba_unmultiplied(80, 78, 76, 100)));  // 40% charcoal
                    ui.add_space(12.0);

                    // Navigation items - clean, minimal
                    self.draw_vokl_nav_button(ui, Tab::AICover, "One Click");

                    ui.add_space(32.0);

                    ui.label(RichText::new("MANUAL")
                        .font(FontId::new(9.0, FontFamily::Proportional))
                        .color(Color32::from_rgba_unmultiplied(80, 78, 76, 100)));  // 40% charcoal
                    ui.add_space(12.0);

                    self.draw_vokl_nav_button(ui, Tab::Separate, "Separate");
                    ui.add_space(6.0);
                    self.draw_vokl_nav_button(ui, Tab::Convert, "Convert");
                    ui.add_space(6.0);
                    self.draw_vokl_nav_button(ui, Tab::Combine, "Combine");

                    ui.add_space(32.0);

                    ui.label(RichText::new("SETUP")
                        .font(FontId::new(9.0, FontFamily::Proportional))
                        .color(Color32::from_rgba_unmultiplied(80, 78, 76, 100)));  // 40% charcoal
                    ui.add_space(12.0);
                    // Flag missing pieces right in the sidebar so they are hard to miss.
                    let needs_attention = self.env.cover_blocker(&self.settings).is_some();
                    self.draw_vokl_nav_button(ui, Tab::Settings, if needs_attention { "Settings  •" } else { "Settings" });
                });
        }
        
        // Bottom panel - minimal VOKL style
        let is_processing = *self.is_processing.lock().unwrap();
        let status = self.status.lock().unwrap().clone();

        if is_processing || !status.is_empty() {
            egui::TopBottomPanel::bottom("status")
                .frame(egui::Frame::none()
                    .fill(theme::BG_PRIMARY)
                    .inner_margin(egui::Margin::symmetric(24.0, 12.0))
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE)))
                .show(ctx, |ui| {
                    let stage = self.progress_stage.lock().unwrap().clone();
                    let detail = self.progress_detail.lock().unwrap().clone();
                    let percent = *self.progress_percent.lock().unwrap();

                    if is_processing {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.add_space(12.0);
                            ui.label(RichText::new(&stage)
                                .font(FontId::new(12.0, FontFamily::Proportional))
                                .color(theme::TEXT_PRIMARY));

                            // Show elapsed time
                            if let Some(start) = *self.process_start_time.lock().unwrap() {
                                let elapsed = start.elapsed();
                                let secs = elapsed.as_secs();
                                let elapsed_str = if secs >= 60 {
                                    format!("{}:{:02}", secs / 60, secs % 60)
                                } else {
                                    format!("{}s", secs)
                                };
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(RichText::new(elapsed_str)
                                        .font(FontId::new(12.0, FontFamily::Monospace))
                                        .color(theme::TEXT_MUTED));
                                });
                            }
                        });

                        ui.add_space(8.0);

                        // Progress bar - muted terracotta, subtle
                        let bar_height = 3.0;
                        let desired_size = Vec2::new(ui.available_width(), bar_height);
                        let (rect, _response) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
                        let painter = ui.painter();

                        // Background track - barely visible
                        painter.rect_filled(rect, Rounding::same(1.5), theme::BORDER_SUBTLE);

                        let progress_width = rect.width() * (percent / 100.0);
                        if progress_width > 2.0 {
                            let progress_rect = egui::Rect::from_min_size(
                                rect.min,
                                Vec2::new(progress_width, bar_height)
                            );
                            // Muted terracotta for warmth
                            painter.rect_filled(progress_rect, Rounding::same(1.5), theme::WAVEFORM_VOCAL);
                        }

                        ctx.request_repaint();

                        ui.add_space(6.0);

                        ui.horizontal(|ui| {
                            if !detail.is_empty() {
                                ui.label(RichText::new(&detail)
                                    .font(FontId::new(10.0, FontFamily::Proportional))
                                    .color(theme::TEXT_MUTED));
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(format!("{:.0}%", percent))
                                    .font(FontId::new(10.0, FontFamily::Proportional))
                                    .color(theme::TEXT_MUTED));
                            });
                        });
                    } else {
                        // Status message
                        let color = if status.contains("Error") || status.starts_with('❌') {
                            theme::ERROR
                        } else if status.contains("Complete") || status.starts_with('✅') {
                            theme::SUCCESS
                        } else {
                            theme::TEXT_SECONDARY
                        };

                        ui.label(RichText::new(&status)
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .color(color));
                    }
                });
        }
        
        // Main panel - generous whitespace, warm paper background
        egui::CentralPanel::default()
            .frame(egui::Frame::none()
                .fill(theme::BG_PRIMARY)
                .inner_margin(egui::Margin { left: 40.0, right: 40.0, top: 32.0, bottom: 24.0 }))
            .show(ctx, |ui| {
                // Make the top area draggable (when no sidebar)
                if self.sidebar_width < 5.0 {
                    let drag_rect = egui::Rect::from_min_size(
                        ui.min_rect().min - Vec2::new(40.0, 32.0),
                        Vec2::new(ui.available_width() + 80.0, 48.0)
                    );
                    let drag_response = ui.interact(drag_rect, ui.id().with("central_drag"), egui::Sense::drag());
                    if drag_response.dragged() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }
                }

                if is_hovering && self.tab != Tab::Combine {
                    // Drop zone overlay - subtle VOKL style
                    let rect = ui.available_rect_before_wrap();
                    ui.painter().rect_filled(rect, Rounding::same(8.0), Color32::from_rgba_unmultiplied(100, 100, 100, 10));
                    ui.painter().rect_stroke(rect, Rounding::same(8.0), Stroke::new(1.0_f32, theme::TEXT_MUTED));

                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(rect.height() / 2.0 - 40.0);
                            ui.label(RichText::new("Drop audio file here")
                                .font(FontId::new(16.0, FontFamily::Proportional))
                                .color(theme::TEXT_PRIMARY));
                            ui.add_space(4.0);
                            ui.label(RichText::new("WAV · MP3 · FLAC · M4A")
                                .font(FontId::new(11.0, FontFamily::Proportional))
                                .color(theme::TEXT_MUTED));
                        });
                    });
                } else {
                    match self.tab {
                        Tab::AICover => self.draw_ai_cover_tab(ui, ctx),
                        Tab::Separate => self.draw_separate_tab(ui, ctx),
                        Tab::Convert => self.draw_convert_tab(ui, ctx),
                        Tab::Combine => self.draw_combine_tab(ui, ctx, is_hovering),
                        Tab::Settings => self.draw_settings_tab(ui),
                    }
                }
            });
        
        // Check if playback finished
        if let Some(idx) = self.playing_file {
            let files = self.separated_files.lock().unwrap();
            if let Some(file) = files.get(idx) {
                if self.get_playback_position() >= file.duration {
                    drop(files);
                    self.stop_playback();
                }
            }
        }
        
        if *self.is_processing.lock().unwrap() || self.playing_file.is_some() {
            ctx.request_repaint();
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// UI HELPERS
// ═══════════════════════════════════════════════════════════════════════════

impl RvcApp {

    /// VOKL minimal navigation button - clean Japanese aesthetics with warm accent
    fn draw_vokl_nav_button(&mut self, ui: &mut egui::Ui, tab: Tab, title: &str) {
        let is_selected = self.tab == tab;
        let desired_size = Vec2::new(ui.available_width(), 36.0);

        let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
        let is_hovered = response.hovered();

        if ui.is_rect_visible(rect) {
            let painter = ui.painter();

            // Subtle warm fill for active/hover
            if is_selected {
                painter.rect_filled(rect, Rounding::same(4.0), theme::ACCENT_SOFT);
                // Small terracotta accent bar on left
                let accent_rect = egui::Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height()));
                painter.rect_filled(accent_rect, Rounding::same(1.5), theme::WAVEFORM_VOCAL);
            } else if is_hovered {
                painter.rect_filled(rect, Rounding::same(4.0), theme::BG_HOVER);
            }

            // Text - slightly bolder when selected
            let text_color = if is_selected { theme::TEXT_PRIMARY } else { theme::TEXT_SECONDARY };

            painter.text(
                Pos2::new(rect.min.x + 14.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                title,
                FontId::new(13.0, FontFamily::Proportional),
                text_color,
            );
        }

        if response.clicked() {
            self.tab = tab;
        }

        if is_hovered {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
    }

}

/// Simple CTA button
fn tactile_button_large(ui: &mut egui::Ui, text: &str, color: Color32, width: f32, enabled: bool) -> egui::Response {
    let desired_size = Vec2::new(width, 40.0);
    let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(desired_size, sense);

    let is_hovered = enabled && response.hovered();

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();

        let fill_color = if !enabled {
            theme::BG_SECONDARY  // Washed out dark grey
        } else if is_hovered {
            theme::ACCENT_HOVER
        } else {
            color
        };

        painter.rect_filled(rect, Rounding::same(8.0), fill_color);

        let text_color = if enabled { theme::TEXT_ON_ACCENT } else { theme::TEXT_MUTED };

        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            FontId::new(14.0, FontFamily::Proportional),
            text_color,
        );
    }

    if is_hovered && enabled {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    response
}

/// A mode option card - toggle with radio indicator
fn mode_option_card(ui: &mut egui::Ui, title: &str, description: &str, selected: bool, color: Color32) -> bool {
    let desired_size = Vec2::new(ui.available_width(), 56.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    let is_hovered = response.hovered();

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();

        // Shadow for hover/selected (tactile lift effect)
        if selected || is_hovered {
            let shadow_offset = if selected { 3.0 } else { 2.0 };
            let shadow_rect = rect.translate(Vec2::new(0.0, shadow_offset));
            painter.rect_filled(
                shadow_rect,
                Rounding::same(12.0),
                Color32::from_rgba_unmultiplied(0, 0, 0, if selected { 25 } else { 15 })
            );
        }

        // Background
        let bg = if selected {
            theme::BG_ELEVATED
        } else if is_hovered {
            theme::BG_SECONDARY
        } else {
            Color32::TRANSPARENT
        };

        let y_offset = if selected { -1.0 } else { 0.0 };
        let card_rect = rect.translate(Vec2::new(0.0, y_offset));

        if selected || is_hovered {
            painter.rect_filled(card_rect, Rounding::same(12.0), bg);
        }

        // Border
        let border = if selected { color } else { theme::BORDER_SUBTLE };
        let stroke_width = if selected { 2.0 } else { 1.0_f32 };
        painter.rect_stroke(card_rect, Rounding::same(12.0), Stroke::new(stroke_width, border));

        // Radio indicator
        let radio_center = Pos2::new(card_rect.min.x + 22.0, card_rect.center().y);
        let radio_radius = 9.0;

        // Radio outer circle (recessed look)
        painter.circle_filled(radio_center, radio_radius, theme::BG_RECESSED);
        painter.circle_stroke(radio_center, radio_radius, Stroke::new(1.5_f32, theme::BORDER));

        // Radio inner dot when selected
        if selected {
            painter.circle_filled(radio_center, 5.0, color);
            // Highlight on the dot
            painter.circle_filled(
                radio_center + Vec2::new(-1.5, -1.5),
                1.5,
                Color32::from_rgba_unmultiplied(255, 255, 255, 80)
            );
        }

        // Text
        let text_x = card_rect.min.x + 44.0;
        let title_color = if selected { theme::TEXT_PRIMARY } else { theme::TEXT_SECONDARY };

        painter.text(
            Pos2::new(text_x, card_rect.min.y + 16.0),
            egui::Align2::LEFT_TOP,
            title,
            FontId::new(13.0, FontFamily::Proportional),
            title_color,
        );

        painter.text(
            Pos2::new(text_x, card_rect.min.y + 34.0),
            egui::Align2::LEFT_TOP,
            description,
            FontId::new(11.0, FontFamily::Proportional),
            theme::TEXT_MUTED,
        );
    }

    if is_hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    response.clicked()
}

/// A pill/toggle button
fn pill_button(ui: &mut egui::Ui, text: &str, selected: bool) -> bool {
    let padding = Vec2::new(18.0, 10.0);
    let font = FontId::new(12.0, FontFamily::Proportional);

    // Calculate size based on text
    let galley = ui.painter().layout_no_wrap(text.to_string(), font.clone(), theme::TEXT_PRIMARY);
    let desired_size = galley.size() + padding * 2.0;

    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    let is_hovered = response.hovered();
    let is_pressed = response.is_pointer_button_down_on();

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();

        let y_offset = if is_pressed { 1.0 } else if is_hovered && !selected { -1.0 } else { 0.0 };

        // Subtle shadow for depth
        if !is_pressed {
            let shadow_rect = rect.translate(Vec2::new(0.0, 2.0));
            painter.rect_filled(
                shadow_rect,
                Rounding::same(8.0),
                Color32::from_rgba_unmultiplied(0, 0, 0, 15)
            );
        }

        let button_rect = rect.translate(Vec2::new(0.0, y_offset));

        let bg_color = if selected {
            theme::ACCENT
        } else if is_hovered {
            theme::BG_ELEVATED
        } else {
            theme::BG_SECONDARY
        };

        painter.rect_filled(button_rect, Rounding::same(8.0), bg_color);

        // Subtle border - always present, stronger when selected
        let border_color = if selected { theme::ACCENT } else { theme::BORDER };
        let border_width = if selected { 1.5 } else { 1.0_f32 };
        painter.rect_stroke(button_rect, Rounding::same(8.0), Stroke::new(border_width, border_color));

        let text_color = if selected { Color32::WHITE } else { theme::TEXT_SECONDARY };
        painter.text(
            button_rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            font,
            text_color,
        );
    }

    if is_hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    response.clicked()
}

impl RvcApp {

    /// Simple section header - professional, no frills
    fn section_header(&self, ui: &mut egui::Ui, title: &str) {
        ui.label(RichText::new(title)
            .font(FontId::new(10.0, FontFamily::Proportional))
            .color(theme::TEXT_MUTED));
        ui.add_space(6.0);
    }

    fn card_frame(&self) -> egui::Frame {
        egui::Frame::none()
            .fill(theme::BG_SECONDARY)
            .rounding(Rounding::same(8.0))
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .inner_margin(egui::Margin::same(16.0))
    }

}

// ═══════════════════════════════════════════════════════════════════════════
// AI COVER TAB (All-in-One)
// ═══════════════════════════════════════════════════════════════════════════

impl RvcApp {
    fn draw_ai_cover_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_processing = *self.is_processing.lock().unwrap();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);

                // Drop zone - professional, simple
                // Input file section - drop zone when empty, waveform player when file selected
                let mut should_load_input = false;
                let mut new_input_path: Option<String> = None;

                if self.cover_input_path.is_empty() {
                    // Empty state - show drop zone
                    let drop_zone_height = 64.0;
                    let (drop_rect, drop_response) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), drop_zone_height),
                        egui::Sense::click()
                    );

                    if ui.is_rect_visible(drop_rect) {
                        let painter = ui.painter();
                        let is_hovered = drop_response.hovered();

                        let bg = if is_hovered { theme::BG_HOVER } else { theme::BG_RECESSED };
                        painter.rect_filled(drop_rect, Rounding::same(8.0), bg);

                        let border_color = if is_hovered { theme::ACCENT } else { theme::BORDER };
                        painter.rect_stroke(drop_rect, Rounding::same(8.0), Stroke::new(1.0_f32, border_color));

                        painter.text(
                            drop_rect.center() - Vec2::new(0.0, 8.0),
                            egui::Align2::CENTER_CENTER,
                            "Drop audio file or click to browse",
                            FontId::new(13.0, FontFamily::Proportional),
                            theme::TEXT_SECONDARY,
                        );
                        painter.text(
                            drop_rect.center() + Vec2::new(0.0, 10.0),
                            egui::Align2::CENTER_CENTER,
                            "WAV · MP3 · FLAC · M4A",
                            FontId::new(11.0, FontFamily::Proportional),
                            theme::TEXT_MUTED,
                        );
                    }

                    if drop_response.clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                            .pick_file()
                        {
                            new_input_path = Some(path.to_string_lossy().to_string());
                            should_load_input = true;
                        }
                    }

                    if drop_response.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                } else {
                    // File selected - show waveform player
                    let player_height = 72.0;
                    let (player_rect, _) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), player_height),
                        egui::Sense::hover()
                    );

                    if ui.is_rect_visible(player_rect) {
                        let painter = ui.painter();

                        // Card background
                        painter.rect_filled(player_rect, Rounding::same(8.0), theme::BG_SECONDARY);
                        painter.rect_stroke(player_rect, Rounding::same(8.0), Stroke::new(0.5_f32, theme::BORDER));

                        // Layout: [Play] [Waveform] [Change]
                        let btn_size = 40.0;
                        let padding = 12.0;
                        let change_btn_width = 60.0;

                        // Play/Pause button
                        let play_btn_center = Pos2::new(player_rect.min.x + padding + btn_size / 2.0, player_rect.center().y);
                        let play_btn_rect = egui::Rect::from_center_size(play_btn_center, Vec2::splat(btn_size));
                        let play_response = ui.interact(play_btn_rect, ui.id().with("input_play"), egui::Sense::click());

                        let play_bg = if play_response.hovered() { theme::ACCENT_HOVER } else { theme::ACCENT };
                        painter.circle_filled(play_btn_center, btn_size / 2.0 - 2.0, play_bg);

                        if self.cover_input_playing {
                            // Pause icon
                            painter.rect_filled(egui::Rect::from_center_size(play_btn_center - Vec2::new(4.0, 0.0), Vec2::new(4.0, 12.0)), Rounding::same(1.0), theme::TEXT_ON_ACCENT);
                            painter.rect_filled(egui::Rect::from_center_size(play_btn_center + Vec2::new(4.0, 0.0), Vec2::new(4.0, 12.0)), Rounding::same(1.0), theme::TEXT_ON_ACCENT);
                        } else {
                            // Play icon
                            let tri = vec![
                                Pos2::new(play_btn_center.x - 4.0, play_btn_center.y - 7.0),
                                Pos2::new(play_btn_center.x - 4.0, play_btn_center.y + 7.0),
                                Pos2::new(play_btn_center.x + 6.0, play_btn_center.y),
                            ];
                            painter.add(egui::Shape::convex_polygon(tri, theme::TEXT_ON_ACCENT, Stroke::NONE));
                        }

                        if play_response.clicked() {
                            if self.cover_input_playing {
                                // Stop playback
                                if let Some(sink) = self.cover_input_sink.take() {
                                    sink.stop();
                                }
                                self.cover_input_playing = false;
                                if let Some(start) = self.cover_input_play_start {
                                    self.cover_input_seek_pos += start.elapsed().as_secs_f32();
                                }
                            } else {
                                // Start playback
                                if let Ok(file) = std::fs::File::open(&self.cover_input_path) {
                                    if let Ok(source) = rodio::Decoder::new(std::io::BufReader::new(file)) {
                                        if let Some(sink) = self.new_sink() {
                                            sink.append(source);
                                            self.cover_input_sink = Some(sink);
                                            self.cover_input_playing = true;
                                            self.cover_input_play_start = Some(Instant::now());
                                        }
                                    }
                                }
                            }
                        }

                        if play_response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }

                        // Waveform area
                        let wf_left = player_rect.min.x + padding + btn_size + padding;
                        let wf_right = player_rect.max.x - padding - change_btn_width - padding;
                        let wf_rect = egui::Rect::from_min_max(
                            Pos2::new(wf_left, player_rect.min.y + 12.0),
                            Pos2::new(wf_right, player_rect.max.y - 20.0)
                        );

                        // Waveform click to seek
                        let wf_response = ui.interact(wf_rect, ui.id().with("input_wf"), egui::Sense::click());

                        painter.rect_filled(wf_rect, Rounding::same(4.0), theme::WAVEFORM_BG);

                        // Draw waveform
                        if !self.cover_input_waveform.is_empty() {
                            let mid_y = wf_rect.center().y;
                            let samples_per_pixel = self.cover_input_waveform.len() as f32 / wf_rect.width();
                            for x in 0..(wf_rect.width() as i32) {
                                let sample_idx = (x as f32 * samples_per_pixel) as usize;
                                if sample_idx < self.cover_input_waveform.len() {
                                    let end_idx = ((x + 1) as f32 * samples_per_pixel) as usize;
                                    let max_amp = self.cover_input_waveform[sample_idx..end_idx.min(self.cover_input_waveform.len())]
                                        .iter().map(|s| s.abs()).fold(0.0f32, |a, b| a.max(b));
                                    let height = max_amp * (wf_rect.height() - 4.0);
                                    let px = wf_rect.min.x + x as f32;
                                    painter.line_segment([Pos2::new(px, mid_y - height / 2.0), Pos2::new(px, mid_y + height / 2.0)], Stroke::new(1.0_f32, theme::WAVEFORM_VOCAL));
                                }
                            }

                            // Playhead
                            let playback_pos = if self.cover_input_playing {
                                self.cover_input_seek_pos + self.cover_input_play_start.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0)
                            } else {
                                self.cover_input_seek_pos
                            };
                            if self.cover_input_duration > 0.0 {
                                let progress = (playback_pos / self.cover_input_duration).clamp(0.0, 1.0);
                                let playhead_x = wf_rect.min.x + progress * wf_rect.width();
                                painter.line_segment([Pos2::new(playhead_x, wf_rect.min.y), Pos2::new(playhead_x, wf_rect.max.y)], Stroke::new(2.0_f32, theme::PLAYHEAD));
                            }
                        }

                        // Seek on click - maintain play/pause state
                        if wf_response.clicked() {
                            if let Some(pos) = wf_response.interact_pointer_pos() {
                                let progress = ((pos.x - wf_rect.min.x) / wf_rect.width()).clamp(0.0, 1.0);
                                let new_pos = progress * self.cover_input_duration;
                                let was_playing = self.cover_input_playing;

                                // Stop current playback
                                if let Some(sink) = self.cover_input_sink.take() { sink.stop(); }
                                self.cover_input_playing = false;
                                self.cover_input_seek_pos = new_pos;

                                // Restart if was playing
                                if was_playing {
                                    if let Ok(file) = std::fs::File::open(&self.cover_input_path) {
                                        if let Ok(source) = rodio::Decoder::new(std::io::BufReader::new(file)) {
                                            // Skip to the seek position
                                            let skip_duration = std::time::Duration::from_secs_f32(new_pos);
                                            let source = source.skip_duration(skip_duration);
                                            if let Some(sink) = self.new_sink() {
                                                sink.append(source);
                                                self.cover_input_sink = Some(sink);
                                                self.cover_input_playing = true;
                                                self.cover_input_play_start = Some(Instant::now());
                                                self.cover_input_seek_pos = new_pos;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Filename below waveform
                        let filename = std::path::Path::new(&self.cover_input_path)
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| "Unknown".to_string());
                        painter.text(
                            Pos2::new(wf_rect.left(), player_rect.max.y - 8.0),
                            egui::Align2::LEFT_CENTER,
                            &filename,
                            FontId::new(10.0, FontFamily::Proportional),
                            theme::TEXT_MUTED,
                        );

                        // Change button
                        let change_btn_rect = egui::Rect::from_min_size(
                            Pos2::new(player_rect.max.x - padding - change_btn_width, player_rect.center().y - 14.0),
                            Vec2::new(change_btn_width, 28.0)
                        );
                        let change_response = ui.interact(change_btn_rect, ui.id().with("input_change"), egui::Sense::click());

                        let change_bg = if change_response.hovered() { theme::BG_HOVER } else { Color32::TRANSPARENT };
                        painter.rect_filled(change_btn_rect, Rounding::same(4.0), change_bg);
                        painter.rect_stroke(change_btn_rect, Rounding::same(4.0), Stroke::new(0.5_f32, theme::BORDER));
                        painter.text(change_btn_rect.center(), egui::Align2::CENTER_CENTER, "Change", FontId::new(11.0, FontFamily::Proportional), theme::TEXT_SECONDARY);

                        if change_response.clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                                .pick_file()
                            {
                                new_input_path = Some(path.to_string_lossy().to_string());
                                should_load_input = true;
                            }
                        }

                        if change_response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                    }

                    // Request repaint while playing
                    if self.cover_input_playing {
                        ctx.request_repaint();
                        // Check if playback finished
                        if let Some(sink) = &self.cover_input_sink {
                            if sink.empty() {
                                self.cover_input_playing = false;
                                self.cover_input_seek_pos = 0.0;
                            }
                        }
                    }
                }

                // Handle drag-and-drop
                ctx.input(|i| {
                    if !i.raw.dropped_files.is_empty() {
                        if let Some(path) = i.raw.dropped_files[0].path.as_ref() {
                            new_input_path = Some(path.to_string_lossy().to_string());
                            should_load_input = true;
                        }
                    }
                });

                // Load new input file and waveform
                if should_load_input {
                    if let Some(path) = new_input_path {
                        // Stop any current playback
                        if let Some(sink) = self.cover_input_sink.take() { sink.stop(); }
                        self.cover_input_playing = false;
                        self.cover_input_seek_pos = 0.0;

                        self.cover_input_path = path.clone();

                        // Load waveform in background
                        let waveform = load_waveform_sync(&path);
                        self.cover_input_waveform = waveform.0;
                        self.cover_input_duration = waveform.1;
                    }
                }

                ui.add_space(16.0);

                // Settings card
                self.card_frame().show(ui, |ui| {
                    self.section_header(ui, "SETTINGS");
                    ui.add_space(8.0);

                    // Two-column layout: Voice Model (left) | Presets (right)
                    let total_width = ui.available_width();
                    let row_height = 80.0;
                    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(total_width, row_height), egui::Sense::hover());

                    // Left column: Voice Model
                    let left_rect = egui::Rect::from_min_size(row_rect.min, Vec2::new(total_width * 0.4, row_height));
                    let mut left_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect).layout(egui::Layout::top_down(egui::Align::LEFT)));

                    left_ui.label(RichText::new("Voice Model")
                        .font(FontId::new(11.0, FontFamily::Proportional))
                        .color(theme::TEXT_LABEL)
                        .strong());
                    left_ui.add_space(8.0);

                    // Voice model: user-chosen .pth or .onnx (nothing is selected by default)
                    let model_display = self.voice_model_button_label();
                    let model_tooltip = {
                        let vm = self.settings.voice_model();
                        if vm.is_empty() {
                            "No voice model selected. Conversion stays disabled until you choose one.".to_string()
                        } else {
                            let show = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".into());
                            format!("ONNX: {}\nPTH: {}\nIndex: {}\nClick to choose a different model.", show(&vm.onnx), show(&vm.pth), show(&vm.index))
                        }
                    };
                    let mut should_browse_model = false;
                    if left_ui.add(egui::Button::new(
                        RichText::new(&model_display)
                            .font(FontId::new(12.0, FontFamily::Proportional))
                            .color(theme::TEXT_PRIMARY)
                    ).fill(theme::BG_ELEVATED).rounding(Rounding::same(4.0)).min_size(Vec2::new(0.0, 32.0)))
                        .on_hover_text(model_tooltip)
                        .clicked() {
                        should_browse_model = true;
                    }
                    if should_browse_model {
                        self.choose_voice_model();
                    }

                    // Right column: Presets
                    let right_rect = egui::Rect::from_min_size(
                        egui::pos2(row_rect.min.x + total_width * 0.4, row_rect.min.y),
                        Vec2::new(total_width * 0.6, row_height)
                    );
                    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect).layout(egui::Layout::top_down(egui::Align::LEFT)));

                    right_ui.label(RichText::new("Conversion")
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .color(theme::TEXT_MUTED));
                    right_ui.add_space(8.0);

                    // Determine which preset is active (all presets leave protect at 0.5, i.e. off)
                    let is_subtle = (self.index_rate - 0.2).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;
                    let is_balanced = (self.index_rate - 0.4).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;
                    let is_heavy = (self.index_rate - 0.7).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;

                    let presets = [
                        ("Subtle", is_subtle, 0.2, 0.5),
                        ("Balanced", is_balanced, 0.4, 0.5),
                        ("Heavy", is_heavy, 0.7, 0.5),
                    ];

                    // Minimal pill toggles - VOKL style
                    right_ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;

                        for (_i, (label, selected, rate, prot)) in presets.iter().enumerate() {
                            let btn_width = 76.0;
                            let btn_height = 32.0;
                            let (btn_rect, response) = ui.allocate_exact_size(Vec2::new(btn_width, btn_height), egui::Sense::click());
                            let is_hovered = response.hovered();

                            if ui.is_rect_visible(btn_rect) {
                                let painter = ui.painter();

                                // Fill only when selected
                                if *selected {
                                    painter.rect_filled(btn_rect, Rounding::same(4.0), theme::ACCENT);
                                } else {
                                    painter.rect_stroke(btn_rect, Rounding::same(4.0), Stroke::new(1.0_f32, if is_hovered { theme::TEXT_PRIMARY } else { theme::BORDER }));
                                }

                                let text_color = if *selected { theme::TEXT_ON_ACCENT } else { theme::TEXT_SECONDARY };
                                painter.text(
                                    btn_rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    *label,
                                    FontId::new(11.0, FontFamily::Proportional),
                                    text_color,
                                );
                            }

                            if response.clicked() {
                                self.index_rate = *rate;
                                self.protect = *prot;
                            }

                            if is_hovered {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                        }
                    });

                    ui.add_space(16.0);

                    // Output modes - multi-select
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Output")
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .color(theme::TEXT_LABEL)
                            .strong());
                        ui.add_space(8.0);
                        ui.label(RichText::new("(choose one)")
                            .font(FontId::new(9.0, FontFamily::Proportional))
                            .color(theme::TEXT_MUTED));

                    });
                    ui.add_space(8.0);

                    // Output style (exactly one): what the converted vocal is made of
                    let modes: [(bool, &str, &str, &str); 3] = [
                        (self.cover_out_simple, "Simple", "All vocals", "cover_out_simple"),
                        (self.cover_out_full, "Full", "Lead + orig. BGV", "cover_out_full"),
                        (self.cover_out_no_bgv, "No BGV", "Lead only", "cover_out_no_bgv"),
                    ];

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;

                        for (selected, label, desc, field) in modes {
                            let btn_width = 110.0;
                            let btn_height = 48.0;
                            let (btn_rect, response) = ui.allocate_exact_size(Vec2::new(btn_width, btn_height), egui::Sense::click());
                            let is_hovered = response.hovered();

                            if ui.is_rect_visible(btn_rect) {
                                let painter = ui.painter();

                                // Background
                                let fill = if is_hovered { theme::BG_HOVER } else { theme::BG_SECONDARY };
                                painter.rect_filled(btn_rect, Rounding::same(8.0), fill);

                                // Border - accent when selected
                                let border_color = if selected { theme::ACCENT } else { theme::BORDER };
                                painter.rect_stroke(btn_rect, Rounding::same(8.0), Stroke::new(if selected { 2.0 } else { 1.0_f32 }, border_color));

                                // Text
                                let text_color = if selected { theme::ACCENT } else { theme::TEXT_SECONDARY };

                                painter.text(
                                    Pos2::new(btn_rect.min.x + 12.0, btn_rect.min.y + 16.0),
                                    egui::Align2::LEFT_CENTER,
                                    label,
                                    FontId::new(13.0, FontFamily::Proportional),
                                    text_color,
                                );

                                painter.text(
                                    Pos2::new(btn_rect.min.x + 12.0, btn_rect.min.y + 34.0),
                                    egui::Align2::LEFT_CENTER,
                                    desc,
                                    FontId::new(11.0, FontFamily::Proportional),
                                    theme::TEXT_MUTED,
                                );
                            }

                            if response.clicked() {
                                // Radio behaviour: one mixer can only show one style
                                self.cover_out_simple = field == "cover_out_simple";
                                self.cover_out_full = field == "cover_out_full";
                                self.cover_out_no_bgv = field == "cover_out_no_bgv";
                            }
                            if is_hovered {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                        }
                    });
                });

                ui.add_space(24.0);

                // Create Cover button - full width charcoal fill (only show when not in mixing stage)
                let mixing_ready = *self.cover_mixing_ready.lock().unwrap();
                if !mixing_ready {
                    let blocker = self.env.cover_blocker(&self.settings);
                    let can_create = !self.cover_input_path.is_empty() && !is_processing && blocker.is_none();
                    let btn_width = ui.available_width();
                    if tactile_button_large(ui, "Create Cover", theme::ACCENT, btn_width, can_create).clicked() {
                        self.start_cover_creation(ctx.clone());
                    }
                    if let Some(reason) = blocker {
                        self.draw_blocker_note(ui, &reason);
                    }
                }

                // Mixing stage UI - show when stems are ready
                if mixing_ready {
                    ui.add_space(16.0);

                    // Check if mix preview finished - reset to beginning
                    if self.is_mix_preview_finished() {
                        self.stop_mix_preview();
                        self.mix_preview_seek_pos = 0.0;  // Reset to beginning
                    }

                    // Spacebar to toggle play/pause
                    if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
                        if self.is_mix_previewing {
                            self.stop_mix_preview();
                        } else {
                            self.start_mix_preview();
                        }
                    }

                    // Request continuous repaint while previewing for smooth playhead
                    if self.is_mix_previewing {
                        ctx.request_repaint();
                    }

                    let is_previewing = self.is_mix_previewing;
                    let stem_duration = *self.cover_stem_duration.lock().unwrap();
                    let playback_pos = self.get_mix_preview_position();  // Shows seek pos even when paused

                    // Get waveform data
                    let vocal_waveform = self.cover_stem_vocal_waveform.lock().unwrap().clone();
                    let original_vocal_waveform = self.cover_stem_original_vocal_waveform.lock().unwrap().clone();
                    let inst_waveform = self.cover_stem_instrumental_waveform.lock().unwrap().clone();
                    let bgv_waveform = self.cover_stem_bgv_waveform.lock().unwrap().clone();

                    // Get stem paths for export
                    let vocal_path = self.cover_stem_vocal.lock().unwrap().clone();
                    let original_vocal_path = self.cover_stem_original_vocal.lock().unwrap().clone();
                    let inst_path = self.cover_stem_instrumental.lock().unwrap().clone();
                    let bgv_path = self.cover_stem_bgv.lock().unwrap().clone();

                    // Create combined waveform for main mix display (average of all stems)
                    let main_waveform: Vec<f32> = if !inst_waveform.is_empty() {
                        inst_waveform.iter().enumerate().map(|(i, &inst)| {
                            let vocal = vocal_waveform.get(i).copied().unwrap_or(0.0);
                            let bgv = bgv_waveform.get(i).copied().unwrap_or(0.0);
                            (inst + vocal + bgv * 0.5).min(1.0)
                        }).collect()
                    } else {
                        Vec::new()
                    };

                    self.card_frame().show(ui, |ui| {
                        self.section_header(ui, "MIX & EXPORT");
                        ui.add_space(12.0);

                        // ══════════════════════════════════════════════════════════════
                        // GRID LAYOUT - Fixed pixel positions for PERFECT alignment
                        // All waveforms share EXACT same left and right edges
                        // ══════════════════════════════════════════════════════════════
                        let left_col = 180.0;      // Left controls column (label + M/S + volume)
                        let right_col = 60.0;      // dB display column
                        let gap = 12.0;            // Gap between columns
                        let main_height = 64.0;    // Main waveform height
                        let stem_height = 48.0;    // Stem waveform height - generous whitespace

                        // Calculate waveform boundaries (shared by ALL rows)
                        let total_width = ui.available_width();
                        let wf_left = left_col + gap;
                        let wf_right = total_width - right_col - gap;
                        let wf_width = wf_right - wf_left;

                        // Track seek position separately from playback
                        let mut main_wf_clicked_pos: Option<f32> = None;

                        // ── MAIN MIX ROW ─────────────────────────────────────────────
                        let (main_row_rect, _) = ui.allocate_exact_size(Vec2::new(total_width, main_height), egui::Sense::hover());
                        let painter = ui.painter();

                        // Play/Pause button (centered in left column)
                        let btn_center = Pos2::new(main_row_rect.min.x + left_col / 2.0, main_row_rect.center().y);
                        let btn_rect = egui::Rect::from_center_size(btn_center, Vec2::splat(40.0));
                        let btn_response = ui.interact(btn_rect, ui.id().with("play_btn"), egui::Sense::click());

                        let bg = if btn_response.hovered() { theme::ACCENT_HOVER } else { theme::ACCENT };
                        painter.circle_filled(btn_center, 18.0, bg);

                        if is_previewing {
                            // Pause icon (two bars)
                            painter.rect_filled(
                                egui::Rect::from_center_size(btn_center - Vec2::new(5.0, 0.0), Vec2::new(4.0, 14.0)),
                                Rounding::same(1.0), theme::TEXT_ON_ACCENT
                            );
                            painter.rect_filled(
                                egui::Rect::from_center_size(btn_center + Vec2::new(5.0, 0.0), Vec2::new(4.0, 14.0)),
                                Rounding::same(1.0), theme::TEXT_ON_ACCENT
                            );
                        } else {
                            // Play icon (triangle)
                            let points = vec![
                                Pos2::new(btn_center.x - 5.0, btn_center.y - 8.0),
                                Pos2::new(btn_center.x - 5.0, btn_center.y + 8.0),
                                Pos2::new(btn_center.x + 8.0, btn_center.y),
                            ];
                            painter.add(egui::Shape::convex_polygon(points, theme::TEXT_ON_ACCENT, Stroke::NONE));
                        }

                        if btn_response.clicked() {
                            if is_previewing { self.stop_mix_preview(); } else { self.start_mix_preview(); }
                        }
                        if btn_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }

                        // Main waveform (exact position)
                        let wf_rect = egui::Rect::from_min_size(
                            Pos2::new(main_row_rect.min.x + wf_left, main_row_rect.min.y),
                            Vec2::new(wf_width, main_height)
                        );
                        let wf_response = ui.interact(wf_rect, ui.id().with("main_wf"), egui::Sense::click());

                        painter.rect_filled(wf_rect, Rounding::same(6.0), theme::WAVEFORM_BG);

                        if !main_waveform.is_empty() {
                            let samples_per_pixel = main_waveform.len() as f32 / wf_rect.width();
                            let mid_y = wf_rect.center().y;
                            let progress = if stem_duration > 0.0 { (playback_pos / stem_duration).clamp(0.0, 1.0) } else { 0.0 };

                            // Draw waveform (no highlight, uniform color)
                            for x in 0..(wf_rect.width() as i32) {
                                let sample_idx = (x as f32 * samples_per_pixel) as usize;
                                if sample_idx < main_waveform.len() {
                                    let end_idx = ((x + 1) as f32 * samples_per_pixel) as usize;
                                    let max_amp = main_waveform[sample_idx..end_idx.min(main_waveform.len())]
                                        .iter().map(|s| s.abs()).fold(0.0f32, |a, b| a.max(b));
                                    let height = max_amp * (main_height - 8.0);
                                    let px = wf_rect.min.x + x as f32;
                                    painter.line_segment([Pos2::new(px, mid_y - height / 2.0), Pos2::new(px, mid_y + height / 2.0)], Stroke::new(1.5_f32, theme::WAVEFORM));
                                }
                            }

                            // Playhead only
                            if stem_duration > 0.0 {
                                let playhead_x = wf_rect.min.x + progress * wf_rect.width();
                                painter.line_segment([Pos2::new(playhead_x, wf_rect.min.y + 2.0), Pos2::new(playhead_x, wf_rect.max.y - 2.0)], Stroke::new(2.0_f32, theme::PLAYHEAD));
                            }
                        }

                        // Time display - left-aligned under waveform (VOKL style)
                        if stem_duration > 0.0 {
                            let time_text = format!("{}:{:02} / {}:{:02}",
                                (playback_pos / 60.0).floor() as i32,
                                (playback_pos % 60.0) as i32,
                                (stem_duration / 60.0).floor() as i32,
                                (stem_duration % 60.0) as i32
                            );
                            painter.text(
                                Pos2::new(wf_rect.min.x, wf_rect.max.y + 4.0),
                                egui::Align2::LEFT_TOP,
                                &time_text,
                                FontId::new(10.0, FontFamily::Proportional),
                                theme::TEXT_MUTED
                            );
                        }

                        if wf_response.clicked() {
                            if let Some(click_pos) = wf_response.interact_pointer_pos() {
                                let click_progress = ((click_pos.x - wf_rect.min.x) / wf_rect.width()).clamp(0.0, 1.0);
                                main_wf_clicked_pos = Some(click_progress * stem_duration);
                            }
                        }
                        if wf_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }

                        ui.add_space(24.0);  // Extra space for timestamp below

                        // ══════════════════════════════════════════════════════════════
                        // STEM ROWS - using absolute positioning for perfect alignment
                        // Waveforms use SAME wf_left and wf_width as main row
                        // ══════════════════════════════════════════════════════════════
                        let mut vol_changed = false;
                        let mut seek_to_time: Option<f32> = None;

                        // Stem data for drawing - order: INST, [BGV if present], VOC
                        // BGV is only present in Full mode; in Simple mode it's baked into VOC
                        // VOKL colors: indigo for instrumental, terracotta for vocals
                        let has_bgv = bgv_path.is_some();
                        let has_original_vocal = original_vocal_path.is_some();
                        let mut stems: Vec<(
                            &str,                    // label
                            &[f32],                  // waveform
                            &Option<PathBuf>,        // path
                            f32,                     // volume (copy)
                            bool,                    // mute (copy)
                            bool,                    // solo (copy)
                            usize,                   // original index for volume updates
                            Color32,                 // waveform color
                        )> = vec![
                            ("Instrumental", &inst_waveform, &inst_path, self.cover_instrumental_vol, self.cover_inst_mute, self.cover_inst_solo, 1, theme::WAVEFORM_INST),
                        ];
                        if has_bgv {
                            stems.push(("Background", &bgv_waveform, &bgv_path, self.cover_bgv_vol, self.cover_bgv_mute, self.cover_bgv_solo, 2, theme::WAVEFORM_BGV));
                        }
                        stems.push(("New Vocal", &vocal_waveform, &vocal_path, self.cover_vocal_vol, self.cover_vocal_mute, self.cover_vocal_solo, 0, theme::WAVEFORM_VOCAL));
                        if has_original_vocal {
                            stems.push(("Original Vocal", &original_vocal_waveform, &original_vocal_path, self.cover_original_vocal_vol, self.cover_original_vocal_mute, self.cover_original_vocal_solo, 3, theme::TEXT_MUTED));
                        }
                        let stem_count = stems.len();

                        // Draw each stem row using absolute positioning
                        for (idx, (label, waveform, _path, volume, muted, soloed, original_index, wf_color)) in stems.iter().enumerate() {
                            let (row_rect, _) = ui.allocate_exact_size(Vec2::new(total_width, stem_height), egui::Sense::hover());
                            let painter = ui.painter();
                            let row_y = row_rect.min.y;
                            let row_x = row_rect.min.x;

                            // Muted items appear grayscale and faded
                            let display_color = if *muted {
                                // Convert to grayscale with reduced opacity
                                let gray = ((wf_color.r() as u16 + wf_color.g() as u16 + wf_color.b() as u16) / 3) as u8;
                                Color32::from_rgba_unmultiplied(gray, gray, gray, 80)
                            } else {
                                *wf_color
                            };

                            // === LEFT COLUMN: Label, M/S, Volume ===
                            // Label - VOKL style left-aligned
                            let label_color = if *muted { theme::TEXT_MUTED } else { theme::TEXT_SECONDARY };
                            painter.text(
                                Pos2::new(row_x + 4.0, row_y + stem_height / 2.0),
                                egui::Align2::LEFT_CENTER,
                                label,
                                FontId::new(11.0, FontFamily::Proportional),
                                label_color
                            );

                            // Mute button - minimal pill toggle
                            let m_rect = egui::Rect::from_min_size(Pos2::new(row_x + 85.0, row_y + 8.0), Vec2::new(20.0, 18.0));
                            let m_response = ui.interact(m_rect, ui.id().with(format!("mute_{}", idx)), egui::Sense::click());
                            let m_bg = if *muted { theme::ERROR } else if m_response.hovered() { theme::BG_HOVER } else { Color32::TRANSPARENT };
                            painter.rect_filled(m_rect, Rounding::same(4.0), m_bg);
                            if !*muted { painter.rect_stroke(m_rect, Rounding::same(4.0), Stroke::new(1.0_f32, theme::BORDER)); }
                            painter.text(m_rect.center(), egui::Align2::CENTER_CENTER, "M", FontId::new(10.0, FontFamily::Proportional), if *muted { Color32::WHITE } else { theme::TEXT_MUTED });
                            if m_response.clicked() {
                                match *original_index {
                                    0 => { self.cover_vocal_mute = !self.cover_vocal_mute; vol_changed = true; }
                                    1 => { self.cover_inst_mute = !self.cover_inst_mute; vol_changed = true; }
                                    2 => { self.cover_bgv_mute = !self.cover_bgv_mute; vol_changed = true; }
                                    3 => { self.cover_original_vocal_mute = !self.cover_original_vocal_mute; vol_changed = true; }
                                    _ => {}
                                }
                            }
                            if m_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }

                            // Solo button - minimal pill toggle
                            let s_rect = egui::Rect::from_min_size(Pos2::new(row_x + 108.0, row_y + 8.0), Vec2::new(20.0, 18.0));
                            let s_response = ui.interact(s_rect, ui.id().with(format!("solo_{}", idx)), egui::Sense::click());
                            let s_bg = if *soloed { theme::SUCCESS } else if s_response.hovered() { theme::BG_HOVER } else { Color32::TRANSPARENT };
                            painter.rect_filled(s_rect, Rounding::same(4.0), s_bg);
                            if !*soloed { painter.rect_stroke(s_rect, Rounding::same(4.0), Stroke::new(1.0_f32, theme::BORDER)); }
                            painter.text(s_rect.center(), egui::Align2::CENTER_CENTER, "S", FontId::new(10.0, FontFamily::Proportional), if *soloed { Color32::WHITE } else { theme::TEXT_MUTED });
                            if s_response.clicked() {
                                match *original_index {
                                    0 => { self.cover_vocal_solo = !self.cover_vocal_solo; vol_changed = true; }
                                    1 => { self.cover_inst_solo = !self.cover_inst_solo; vol_changed = true; }
                                    2 => { self.cover_bgv_solo = !self.cover_bgv_solo; vol_changed = true; }
                                    3 => { self.cover_original_vocal_solo = !self.cover_original_vocal_solo; vol_changed = true; }
                                    _ => {}
                                }
                            }
                            if s_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }

                            // Volume - dB display right-aligned (VOKL style)
                            let vol_rect = egui::Rect::from_min_size(Pos2::new(row_x + 134.0, row_y + 8.0), Vec2::new(40.0, 18.0));
                            let vol_response = ui.interact(vol_rect, ui.id().with(format!("vol_{}", idx)), egui::Sense::click_and_drag());
                            painter.rect_stroke(vol_rect, Rounding::same(4.0), Stroke::new(1.0_f32, if vol_response.hovered() || vol_response.dragged() { theme::TEXT_PRIMARY } else { theme::BORDER }));
                            let db = if *volume > 0.0 { 20.0 * volume.log10() } else { -60.0 };
                            let display = if db.abs() < 0.5 { "0".to_string() } else { format!("{:+.0}", db) };
                            painter.text(vol_rect.center(), egui::Align2::CENTER_CENTER, &display, FontId::new(10.0, FontFamily::Proportional), theme::TEXT_PRIMARY);

                            if vol_response.dragged() {
                                let delta = vol_response.drag_delta();
                                let adjustment = -delta.y * 0.015;
                                match *original_index {
                                    0 => { self.cover_vocal_vol = (self.cover_vocal_vol + adjustment).clamp(0.0, 2.0); vol_changed = true; }
                                    1 => { self.cover_instrumental_vol = (self.cover_instrumental_vol + adjustment).clamp(0.0, 2.0); vol_changed = true; }
                                    2 => { self.cover_bgv_vol = (self.cover_bgv_vol + adjustment).clamp(0.0, 2.0); vol_changed = true; }
                                    3 => { self.cover_original_vocal_vol = (self.cover_original_vocal_vol + adjustment).clamp(0.0, 2.0); vol_changed = true; }
                                    _ => {}
                                }
                            }
                            if vol_response.double_clicked() {
                                match *original_index {
                                    0 => { self.cover_vocal_vol = 1.0; vol_changed = true; }
                                    1 => { self.cover_instrumental_vol = 1.0; vol_changed = true; }
                                    2 => { self.cover_bgv_vol = 1.0; vol_changed = true; }
                                    3 => { self.cover_original_vocal_vol = 1.0; vol_changed = true; }
                                    _ => {}
                                }
                            }
                            if vol_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical); }

                            // === WAVEFORM (same position as main) ===
                            let stem_wf_rect = egui::Rect::from_min_size(
                                Pos2::new(row_x + wf_left, row_y),
                                Vec2::new(wf_width, stem_height)
                            );
                            let stem_wf_response = ui.interact(stem_wf_rect, ui.id().with(format!("stem_wf_{}", idx)), egui::Sense::click());

                            painter.rect_filled(stem_wf_rect, Rounding::same(4.0), theme::WAVEFORM_BG);

                            if !waveform.is_empty() {
                                let samples_per_pixel = waveform.len() as f32 / stem_wf_rect.width();
                                let mid_y = stem_wf_rect.center().y;
                                let wf_h = stem_wf_rect.height() - 4.0;
                                let progress = if stem_duration > 0.0 { (playback_pos / stem_duration).clamp(0.0, 1.0) } else { 0.0 };

                                // Waveform bars with stem-specific color
                                for x in 0..(stem_wf_rect.width() as i32) {
                                    let sample_idx = (x as f32 * samples_per_pixel) as usize;
                                    if sample_idx < waveform.len() {
                                        let end_idx = ((x + 1) as f32 * samples_per_pixel) as usize;
                                        let max_amp = waveform[sample_idx..end_idx.min(waveform.len())]
                                            .iter().map(|s| s.abs()).fold(0.0f32, |a, b| a.max(b));
                                        let height = max_amp * wf_h;
                                        let px = stem_wf_rect.min.x + x as f32;
                                        painter.line_segment(
                                            [Pos2::new(px, mid_y - height / 2.0), Pos2::new(px, mid_y + height / 2.0)],
                                            Stroke::new(1.0_f32, display_color)
                                        );
                                    }
                                }

                                // Playhead only
                                if stem_duration > 0.0 {
                                    let playhead_x = stem_wf_rect.min.x + progress * stem_wf_rect.width();
                                    painter.line_segment(
                                        [Pos2::new(playhead_x, stem_wf_rect.min.y + 1.0), Pos2::new(playhead_x, stem_wf_rect.max.y - 1.0)],
                                        Stroke::new(1.5_f32, theme::PLAYHEAD)
                                    );
                                }
                            }

                            // Click to seek
                            if stem_wf_response.clicked() {
                                if let Some(click_pos) = stem_wf_response.interact_pointer_pos() {
                                    let click_progress = ((click_pos.x - stem_wf_rect.min.x) / stem_wf_rect.width()).clamp(0.0, 1.0);
                                    seek_to_time = Some(click_progress * stem_duration);
                                }
                            }
                            if stem_wf_response.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }

                            // === dB LEVEL (right-aligned, VOKL style) ===
                            let db = if *volume > 0.0 { 20.0 * volume.log10() } else { -60.0 };
                            let db_text = format!("{:.0} dB", db);
                            painter.text(
                                Pos2::new(row_x + total_width - 8.0, row_y + stem_height / 2.0),
                                egui::Align2::RIGHT_CENTER,
                                &db_text,
                                FontId::new(11.0, FontFamily::Proportional),
                                theme::TEXT_MUTED
                            );

                            // Spacing between rows - generous whitespace
                            if idx < stem_count - 1 {
                                ui.add_space(8.0);
                            }
                        }

                        // Update volumes in real-time
                        if vol_changed {
                            self.update_mix_volumes();
                        }

                        // Handle seek from waveform clicks
                        if let Some(seek_time) = seek_to_time {
                            self.set_mix_preview_seek_pos(seek_time);
                        }

                        // Handle seek from main waveform click
                        if let Some(seek_time) = main_wf_clicked_pos {
                            self.set_mix_preview_seek_pos(seek_time);
                        }

                        ui.add_space(24.0);

                        // ══════════════════════════════════════════════════════════════
                        // VOCAL FX - Clean grid layout with on/off switches
                        // ══════════════════════════════════════════════════════════════
                        ui.label(RichText::new("Vocal FX")
                            .font(FontId::new(10.0, FontFamily::Proportional))
                            .color(Color32::from_rgba_unmultiplied(80, 80, 80, 100)));  // 40% charcoal
                        ui.add_space(12.0);

                        // Consistent 3-column grid: Label | Preset/Toggle | Value
                        let btn_width = 110.0;  // Same width for all buttons/dropdowns
                        let val_width = 70.0;   // Same width for all value controls

                        egui::Grid::new("vocal_fx_grid")
                            .num_columns(3)
                            .spacing([16.0, 12.0])
                            .min_col_width(70.0)
                            .show(ui, |ui| {
                                // Gate row
                                ui.label(RichText::new("Gate").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let gate_text = if self.gate_enabled { "On" } else { "Off" };
                                let gate_fill = if self.gate_enabled { theme::BG_ELEVATED } else { Color32::TRANSPARENT };
                                if ui.add(egui::Button::new(RichText::new(format!("{}  ▾", gate_text)).font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY)).min_size(Vec2::new(btn_width, 32.0)).fill(gate_fill).stroke(Stroke::new(0.5_f32, theme::BORDER)).rounding(Rounding::same(4.0))).clicked() {
                                    self.gate_enabled = !self.gate_enabled;
                                    if !self.gate_enabled { self.gate_threshold_db = -60.0; } else { self.gate_threshold_db = -40.0; }
                                    self.update_effect_params();
                                }
                                let gate_val = format!("{:.0} dB", self.gate_threshold_db);
                                let (gate_rect, gate_resp) = ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::click_and_drag());
                                ui.painter().rect_stroke(gate_rect, Rounding::same(4.0), Stroke::new(0.5_f32, theme::BORDER));
                                ui.painter().text(gate_rect.center(), egui::Align2::CENTER_CENTER, &gate_val, FontId::new(12.0, FontFamily::Proportional), if self.gate_enabled { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED });
                                if gate_resp.dragged() && self.gate_enabled { self.gate_threshold_db = (self.gate_threshold_db - gate_resp.drag_delta().y * 0.3).clamp(-55.0, -20.0); self.update_effect_params(); }
                                if gate_resp.double_clicked() { self.gate_threshold_db = -40.0; self.update_effect_params(); }
                                if gate_resp.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical); }
                                ui.end_row();

                                // Drive row
                                ui.label(RichText::new("Drive").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let drive_text = if self.drive_enabled { "On" } else { "Off" };
                                let drive_fill = if self.drive_enabled { theme::BG_ELEVATED } else { Color32::TRANSPARENT };
                                if ui.add(egui::Button::new(RichText::new(format!("{}  ▾", drive_text)).font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY)).min_size(Vec2::new(btn_width, 32.0)).fill(drive_fill).stroke(Stroke::new(0.5_f32, theme::BORDER)).rounding(Rounding::same(4.0))).clicked() {
                                    self.drive_enabled = !self.drive_enabled;
                                    if !self.drive_enabled { self.input_gain_db = 0.0; } else { self.input_gain_db = 3.0; }
                                    self.update_effect_params();
                                }
                                let drive_val = format!("{:+.0} dB", self.input_gain_db);
                                let (drive_rect, drive_resp) = ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::click_and_drag());
                                ui.painter().rect_stroke(drive_rect, Rounding::same(4.0), Stroke::new(0.5_f32, theme::BORDER));
                                ui.painter().text(drive_rect.center(), egui::Align2::CENTER_CENTER, &drive_val, FontId::new(12.0, FontFamily::Proportional), if self.drive_enabled { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED });
                                if drive_resp.dragged() && self.drive_enabled { self.input_gain_db = (self.input_gain_db - drive_resp.drag_delta().y * 0.2).clamp(-12.0, 24.0); self.update_effect_params(); }
                                if drive_resp.double_clicked() { self.input_gain_db = 3.0; self.update_effect_params(); }
                                if drive_resp.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical); }
                                ui.end_row();

                                // Compressor row
                                ui.label(RichText::new("Comp").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let comp_presets = [CompressorPreset::Off, CompressorPreset::Gentle, CompressorPreset::Vocal, CompressorPreset::Aggressive, CompressorPreset::Limiter];
                                egui::ComboBox::from_id_salt("comp_grid").selected_text(self.comp_preset.label()).width(btn_width - 20.0).show_ui(ui, |ui| {
                                    for preset in comp_presets { if ui.selectable_value(&mut self.comp_preset, preset, preset.label()).changed() { self.update_effect_params(); }}
                                });
                                let gr = self.effect_params.comp_gain_reduction.load();
                                let gr_text = format!("-{:.0}", gr);
                                let (gr_rect, _) = ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::hover());
                                ui.painter().text(gr_rect.center(), egui::Align2::CENTER_CENTER, &gr_text, FontId::new(12.0, FontFamily::Proportional), theme::TEXT_MUTED);
                                ui.end_row();

                                // EQ row
                                ui.label(RichText::new("EQ").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let eq_presets = [EqPreset::Off, EqPreset::VocalPresence, EqPreset::VocalWarm, EqPreset::VocalBright, EqPreset::VocalRadio, EqPreset::DeEss];
                                egui::ComboBox::from_id_salt("eq_grid").selected_text(self.eq_preset.label()).width(btn_width - 20.0).show_ui(ui, |ui| {
                                    for preset in eq_presets { if ui.selectable_value(&mut self.eq_preset, preset, preset.label()).changed() { self.update_effect_params(); }}
                                });
                                ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::hover()); // spacer
                                ui.end_row();

                                // Reverb row
                                ui.label(RichText::new("Reverb").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let reverb_presets = [ReverbPreset::Off, ReverbPreset::Room, ReverbPreset::Hall, ReverbPreset::Plate, ReverbPreset::Cathedral];
                                let old_reverb = self.reverb_preset;
                                egui::ComboBox::from_id_salt("reverb_grid").selected_text(self.reverb_preset.label()).width(btn_width - 20.0).show_ui(ui, |ui| {
                                    for preset in reverb_presets { ui.selectable_value(&mut self.reverb_preset, preset, preset.label()); }
                                });
                                if self.reverb_preset != old_reverb { let (_, _, w) = self.reverb_preset.params(); self.reverb_wet = w; self.update_effect_params(); }
                                let wet_text = format!("{:.0}%", self.reverb_wet * 100.0);
                                let (reverb_rect, reverb_resp) = ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::click_and_drag());
                                ui.painter().rect_stroke(reverb_rect, Rounding::same(4.0), Stroke::new(0.5_f32, theme::BORDER));
                                ui.painter().text(reverb_rect.center(), egui::Align2::CENTER_CENTER, &wet_text, FontId::new(12.0, FontFamily::Proportional), theme::TEXT_PRIMARY);
                                if reverb_resp.dragged() { self.reverb_wet = (self.reverb_wet - reverb_resp.drag_delta().y * 0.01).clamp(0.0, 1.0); self.update_effect_params(); }
                                if reverb_resp.double_clicked() { self.reverb_wet = 0.20; self.update_effect_params(); }
                                if reverb_resp.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical); }
                                ui.end_row();

                                // Delay row
                                ui.label(RichText::new("Delay").font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
                                let delay_presets = [DelayPreset::Off, DelayPreset::Slap, DelayPreset::Short, DelayPreset::Quarter, DelayPreset::Dotted];
                                let old_delay = self.delay_preset;
                                egui::ComboBox::from_id_salt("delay_grid").selected_text(self.delay_preset.label()).width(btn_width - 20.0).show_ui(ui, |ui| {
                                    for preset in delay_presets { ui.selectable_value(&mut self.delay_preset, preset, preset.label()); }
                                });
                                if self.delay_preset != old_delay { let (_, _, w) = self.delay_preset.params(); self.delay_wet = w; self.update_effect_params(); }
                                let delay_text = format!("{:.0}%", self.delay_wet * 100.0);
                                let (delay_rect, delay_resp) = ui.allocate_exact_size(Vec2::new(val_width, 32.0), egui::Sense::click_and_drag());
                                ui.painter().rect_stroke(delay_rect, Rounding::same(4.0), Stroke::new(0.5_f32, theme::BORDER));
                                ui.painter().text(delay_rect.center(), egui::Align2::CENTER_CENTER, &delay_text, FontId::new(12.0, FontFamily::Proportional), theme::TEXT_PRIMARY);
                                if delay_resp.dragged() { self.delay_wet = (self.delay_wet - delay_resp.drag_delta().y * 0.01).clamp(0.0, 1.0); self.update_effect_params(); }
                                if delay_resp.double_clicked() { self.delay_wet = 0.10; self.update_effect_params(); }
                                if delay_resp.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical); }
                                ui.end_row();
                            });

                        ui.add_space(32.0);

                        // ══════════════════════════════════════════════════════════════
                        // EXPORT BUTTONS - VOKL style: quiet outlined rectangles
                        // ══════════════════════════════════════════════════════════════
                        let mut export_wav = false;
                        let mut export_mp3 = false;

                        ui.horizontal(|ui| {
                            // Export WAV - soft charcoal fill (primary action)
                            let wav_rect = Vec2::new(100.0, 36.0);
                            let wav_btn = egui::Button::new(
                                RichText::new("Export WAV")
                                    .font(FontId::new(12.0, FontFamily::Proportional))
                                    .color(theme::TEXT_ON_ACCENT)
                            ).fill(theme::ACCENT).rounding(Rounding::same(4.0)).min_size(wav_rect);
                            // No export or Start New while any job (incl. another export) runs
                            if ui.add_enabled(!is_processing, wav_btn).clicked() {
                                export_wav = true;
                            }

                            ui.add_space(12.0);

                            // Export MP3 - outlined
                            let mp3_btn = egui::Button::new(
                                RichText::new("Export MP3")
                                    .font(FontId::new(12.0, FontFamily::Proportional))
                                    .color(theme::TEXT_SECONDARY)
                            ).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, theme::BORDER)).rounding(Rounding::same(4.0)).min_size(wav_rect);
                            if ui.add_enabled(!is_processing, mp3_btn).clicked() {
                                export_mp3 = true;
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                // Start New - very subtle
                                if ui.add_enabled(!is_processing, egui::Button::new(
                                    RichText::new("Start New").font(FontId::new(11.0, FontFamily::Proportional)).color(theme::TEXT_MUTED)
                                ).fill(Color32::TRANSPARENT).rounding(Rounding::same(4.0))).clicked() {
                                    self.show_start_new_confirm = true;
                                }
                            });
                        });

                        // Handle exports
                        if export_wav {
                            self.stop_mix_preview();
                            self.export_mix_direct("wav", ctx.clone());
                        }
                        if export_mp3 {
                            self.stop_mix_preview();
                            self.export_mix_direct("mp3", ctx.clone());
                        }

                        // Confirmation dialog
                        if self.show_start_new_confirm && !is_processing {
                            egui::Window::new("Start New")
                                .collapsible(false)
                                .resizable(false)
                                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                                .frame(egui::Frame::window(&ctx.style()).fill(theme::BG_PRIMARY))
                                .show(ctx, |ui| {
                                    ui.add_space(8.0);
                                    ui.label(RichText::new("Start a new project?")
                                        .font(FontId::new(14.0, FontFamily::Proportional))
                                        .color(theme::TEXT_PRIMARY));
                                    ui.add_space(4.0);
                                    ui.label(RichText::new("Current progress will be lost.")
                                        .font(FontId::new(12.0, FontFamily::Proportional))
                                        .color(theme::TEXT_SECONDARY));
                                    ui.add_space(16.0);
                                    ui.horizontal(|ui| {
                                        if ui.add(egui::Button::new(
                                            RichText::new("Yes, start new").color(theme::TEXT_ON_ACCENT)
                                        ).fill(theme::ACCENT).min_size(Vec2::new(100.0, 32.0)).rounding(Rounding::same(4.0))).clicked() {
                                            self.stop_mix_preview();
                                            self.stop_playback();
                                            *self.cover_mixing_ready.lock().unwrap() = false;
                                            for stem in [&self.cover_stem_vocal, &self.cover_stem_original_vocal, &self.cover_stem_instrumental, &self.cover_stem_bgv] {
                                                *stem.lock().unwrap() = None;
                                            }
                                            self.mix_preview_seek_pos = 0.0;
                                            *self.mix_pcm_cache.lock().unwrap() = None;
                                            // Drop only this cover's work folder; other tabs keep theirs
                                            self.retire_run_dir(RunSlot::Cover);
                                            self.cover_input_path.clear();
                                            self.show_start_new_confirm = false;
                                        }
                                        ui.add_space(8.0);
                                        if ui.add(egui::Button::new(
                                            RichText::new("Cancel").color(theme::TEXT_SECONDARY)
                                        ).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, theme::BORDER)).min_size(Vec2::new(80.0, 32.0)).rounding(Rounding::same(4.0))).clicked() {
                                            self.show_start_new_confirm = false;
                                        }
                                    });
                                });
                        }
                    });
                }

                ui.add_space(20.0);
            });
    }

    fn start_cover_creation(&mut self, ctx: egui::Context) {
        self.refresh_env();
        if let Some(reason) = self.env.cover_blocker(&self.settings) {
            *self.status.lock().unwrap() = format!("Error: {}", reason);
            return;
        }
        let job = match self.conversion_job() {
            Ok(job) => job,
            Err(reason) => {
                *self.status.lock().unwrap() = format!("Error: {}", reason);
                return;
            }
        };
        let input = self.cover_input_path.clone();
        let style = if self.cover_out_full {
            CoverStyle::Full
        } else if self.cover_out_no_bgv {
            CoverStyle::NoBgv
        } else {
            CoverStyle::Simple
        };
        // Every run works in its own fresh folder (see new_run_dir).
        let run_dir = match self.begin_run(RunSlot::Cover, "cover") {
            Ok(dir) => dir,
            Err(e) => {
                *self.status.lock().unwrap() = format!("Error: {}", e);
                return;
            }
        };

        let status = self.status.clone();
        let is_processing = self.is_processing.clone();
        let progress_stage = self.progress_stage.clone();
        let progress_detail = self.progress_detail.clone();
        let progress_percent = self.progress_percent.clone();
        let process_start_time = self.process_start_time.clone();

        // Mixing stage state
        let cover_mixing_ready = self.cover_mixing_ready.clone();
        let cover_stem_vocal = self.cover_stem_vocal.clone();
        let cover_stem_original_vocal = self.cover_stem_original_vocal.clone();
        let cover_stem_instrumental = self.cover_stem_instrumental.clone();
        let cover_stem_bgv = self.cover_stem_bgv.clone();
        let cover_stem_vocal_waveform = self.cover_stem_vocal_waveform.clone();
        let cover_stem_original_vocal_waveform = self.cover_stem_original_vocal_waveform.clone();
        let cover_stem_instrumental_waveform = self.cover_stem_instrumental_waveform.clone();
        let cover_stem_bgv_waveform = self.cover_stem_bgv_waveform.clone();
        let cover_stem_duration = self.cover_stem_duration.clone();
        let mix_pcm_cache = self.mix_pcm_cache.clone();


        *is_processing.lock().unwrap() = true;
        *process_start_time.lock().unwrap() = Some(Instant::now());
        *progress_stage.lock().unwrap() = "Creating AI cover...".to_string();
        *progress_detail.lock().unwrap() = "Starting...".to_string();
        *progress_percent.lock().unwrap() = 0.0;
        *cover_mixing_ready.lock().unwrap() = false;
        *cover_stem_vocal.lock().unwrap() = None;
        *cover_stem_original_vocal.lock().unwrap() = None;
        *cover_stem_instrumental.lock().unwrap() = None;
        *cover_stem_bgv.lock().unwrap() = None;

        std::thread::spawn(move || {
            let run_dir_str = run_dir.to_string_lossy().to_string();
            let fail = |e: String| {
                *status.lock().unwrap() = format!("Error: {}", e);
                *is_processing.lock().unwrap() = false;
                ctx.request_repaint();
            };

            // Simple converts the full vocal; Full and No BGV convert the lead
            // vocal from a karaoke split (Full keeps the original BGVs as a stem).
            let needs_lead_split = style != CoverStyle::Simple;
            let total_steps = if needs_lead_split { 4 } else { 3 };

            // Step 1: Separate vocals from instrumental
            *progress_stage.lock().unwrap() = format!("Step 1/{}: Separating vocals...", total_steps);
            *progress_detail.lock().unwrap() = "Loading AI model...".to_string();
            *progress_percent.lock().unwrap() = 5.0;
            ctx.request_repaint();

            let (vocal_path, instrumental_path) = match Self::run_separation_for_cover(
                &input,
                &run_dir_str,
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                &progress_detail,
                &progress_percent,
                &ctx,
                5.0,
                if needs_lead_split { 20.0 } else { 40.0 },
            ) {
                Ok(paths) => paths,
                Err(e) => return fail(e),
            };

            // Step 2 (Full / No BGV): split lead vocal from backing vocals
            let (source_vocal, bgv_path) = if needs_lead_split {
                *progress_stage.lock().unwrap() = format!("Step 2/{}: Extracting harmonies...", total_steps);
                *progress_detail.lock().unwrap() = "Loading AI model...".to_string();
                *progress_percent.lock().unwrap() = 25.0;
                ctx.request_repaint();
                match Self::run_separation_for_cover(
                    &vocal_path,
                    &run_dir_str,
                    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                    &progress_detail,
                    &progress_percent,
                    &ctx,
                    25.0,
                    40.0,
                ) {
                    Ok((lead, bgv)) => (lead, Some(bgv)),
                    Err(e) => return fail(e),
                }
            } else {
                (vocal_path.clone(), None)
            };

            // Convert the chosen vocal
            let convert_step = total_steps - 1;
            *progress_stage.lock().unwrap() = format!(
                "Step {}/{}: Converting {} vocal...",
                convert_step,
                total_steps,
                if needs_lead_split { "lead" } else { "full" }
            );
            *progress_detail.lock().unwrap() = "Loading voice model...".to_string();
            *progress_percent.lock().unwrap() = 45.0;
            ctx.request_repaint();

            let converted = run_dir.join("converted_vocal.wav");
            if let Err(e) = Self::run_rvc_for_cover(
                &job,
                &source_vocal,
                &converted.to_string_lossy(),
                &progress_detail,
                &progress_percent,
                &ctx,
                45.0,
                85.0,
            ) {
                return fail(e);
            }

            *progress_stage.lock().unwrap() = format!("Step {}/{}: Ready for mixing!", total_steps, total_steps);
            *progress_detail.lock().unwrap() = "Adjust levels and click Export".to_string();
            *progress_percent.lock().unwrap() = 90.0;
            ctx.request_repaint();

            // Stems for the mixer. The original vocal is the same part before
            // conversion (full or lead), for A/B comparison.
            let vocal_path = converted;
            let original_vocal_before_conversion = source_vocal;
            let bgv_path = if style == CoverStyle::Full { bgv_path } else { None };
            *cover_stem_vocal.lock().unwrap() = Some(vocal_path.clone());
            *cover_stem_original_vocal.lock().unwrap() = Some(PathBuf::from(&original_vocal_before_conversion));
            *cover_stem_instrumental.lock().unwrap() = Some(PathBuf::from(&instrumental_path));
            *cover_stem_bgv.lock().unwrap() = bgv_path.as_ref().map(PathBuf::from);

            // Load waveforms for each stem
            let (vocal_wf, _) = load_waveform(&vocal_path);
            let (original_vocal_wf, _) = load_waveform(&PathBuf::from(&original_vocal_before_conversion));
            let (inst_wf, inst_duration) = load_waveform(&PathBuf::from(&instrumental_path));
            let bgv_wf = bgv_path.as_ref().map(|p| load_waveform(&PathBuf::from(p)).0).unwrap_or_default();

            *cover_stem_vocal_waveform.lock().unwrap() = vocal_wf;
            *cover_stem_original_vocal_waveform.lock().unwrap() = original_vocal_wf;
            *cover_stem_instrumental_waveform.lock().unwrap() = inst_wf;
            *cover_stem_bgv_waveform.lock().unwrap() = bgv_wf;
            *cover_stem_duration.lock().unwrap() = inst_duration;  // Use instrumental as reference

            // Decode the stems for the mixer now (off the UI thread), so the
            // first Play and every seek start instantly.
            *progress_detail.lock().unwrap() = "Preparing mixer...".to_string();
            ctx.request_repaint();
            let key: MixKey = [
                Some(vocal_path.clone()),
                Some(PathBuf::from(&instrumental_path)),
                bgv_path.as_ref().map(PathBuf::from),
                Some(PathBuf::from(&original_vocal_before_conversion)),
            ];
            if let Err(e) = cached_mix_tracks(&mix_pcm_cache, &key) {
                return fail(e);
            }

            // Mark mixing stage as ready
            *cover_mixing_ready.lock().unwrap() = true;
            *progress_percent.lock().unwrap() = 100.0;
            *is_processing.lock().unwrap() = false;
            *status.lock().unwrap() = "Stems ready - adjust levels and export".to_string();
            ctx.request_repaint();
        });
    }

    /// Export the mix exactly as previewed: levels, mute/solo and Vocal FX are
    /// rendered offline through the preview's own mixer.
    fn export_mix_direct(&mut self, format: &str, ctx: egui::Context) {
        if *self.is_processing.lock().unwrap() {
            return; // the buttons are disabled too; never run two jobs at once
        }
        let Some(key) = self.mix_key() else {
            *self.status.lock().unwrap() = "Error: Stems not ready".to_string();
            return;
        };
        let mix_pcm_cache = self.mix_pcm_cache.clone();

        // Suggested filename, in the output folder from Settings
        let song_title = std::path::Path::new(&self.cover_input_path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "cover".to_string());
        let model_name = self.voice_model_name();
        let suggested_name = format!("{} ({} Cover).{}", song_title, model_name, format);
        let output_dir = self.output_dir_for_dialogs();

        let filter_name = if format == "mp3" { "MP3 Audio" } else { "WAV Audio" };
        let Some(output_path) = rfd::FileDialog::new()
            .set_directory(&output_dir)
            .set_file_name(&suggested_name)
            .add_filter(filter_name, &[format])
            .save_file()
        else {
            return;
        };

        // Freeze exactly what the preview is playing right now.
        self.update_effect_params();
        let levels = self.mix_levels();
        let params = self.effect_params.snapshot();

        let temp_dir = self.temp_dir.clone();
        let status = self.status.clone();
        let is_processing = self.is_processing.clone();
        let progress_stage = self.progress_stage.clone();
        let progress_detail = self.progress_detail.clone();
        let progress_percent = self.progress_percent.clone();
        let format = format.to_string();

        *is_processing.lock().unwrap() = true;
        *progress_stage.lock().unwrap() = "Exporting...".to_string();
        *progress_detail.lock().unwrap() = "Rendering mix with Vocal FX...".to_string();
        *progress_percent.lock().unwrap() = 20.0;
        ctx.request_repaint();

        std::thread::spawn(move || {
            let result = (|| -> Result<(), String> {
                let tracks = cached_mix_tracks(&mix_pcm_cache, &key)?;
                let mixed = render_mix(tracks, levels, params);
                *progress_percent.lock().unwrap() = 70.0;
                *progress_detail.lock().unwrap() = format!("Writing {} file...", format.to_uppercase());
                ctx.request_repaint();

                if format == "mp3" {
                    let wav = temp_dir.join(unique_name(EXPORT_TEMP_PREFIX, Some("wav")));
                    write_wav_16(&wav, &mixed, MIX_SAMPLE_RATE, 2).map_err(|e| {
                        let _ = std::fs::remove_file(&wav);
                        format!("Could not write {}: {}", wav.display(), e)
                    })?;
                    let out = tool_command(Tool::Ffmpeg)
                        .args(["-v", "error", "-y", "-i"])
                        .arg(&wav)
                        .args(["-codec:a", "libmp3lame", "-qscale:a", "2"])
                        .arg(&output_path)
                        .output();
                    let _ = std::fs::remove_file(&wav);
                    match out {
                        Ok(o) if o.status.success() => Ok(()),
                        Ok(o) => Err(format!(
                            "MP3 encoding failed: {}",
                            String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("unknown error")
                        )),
                        Err(e) => Err(format!("Could not run ffmpeg: {}", e)),
                    }
                } else {
                    // Write next to the target, then rename: no half-written files.
                    let part = output_path.with_extension("wav.part");
                    write_wav_16(&part, &mixed, MIX_SAMPLE_RATE, 2).map_err(|e| {
                        let _ = std::fs::remove_file(&part);
                        format!("Could not write {}: {}", part.display(), e)
                    })?;
                    std::fs::rename(&part, &output_path).map_err(|e| {
                        let _ = std::fs::remove_file(&part);
                        format!("Could not save {}: {}", output_path.display(), e)
                    })
                }
            })();

            *status.lock().unwrap() = match result {
                Ok(()) => format!("Exported to {}", output_path.display()),
                Err(e) => format!("Error: {}", e),
            };
            *progress_percent.lock().unwrap() = 100.0;
            *is_processing.lock().unwrap() = false;
            ctx.request_repaint();
        });
    }

    fn run_separation_for_cover(
        input: &str,
        output_dir: &str,
        model: &str,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
        progress_min: f32,
        progress_max: f32,
    ) -> Result<(String, String), String> {
        let output_path = PathBuf::from(output_dir);
        let files_before: std::collections::HashSet<_> = std::fs::read_dir(&output_path)
            .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        let mut cmd = audio_separator_command();
        cmd.arg(input)
            .arg("-m").arg(model)
            .arg("--output_dir").arg(output_dir)
            .arg("--output_format").arg("wav");
        run_streaming(cmd, "Separation", |line| {
            if let Some(raw_pct) = parse_progress_percent(line) {
                *progress_percent.lock().unwrap() = progress_min + (raw_pct / 100.0) * (progress_max - progress_min);
                *progress_detail.lock().unwrap() = "Processing audio...".to_string();
                ctx.request_repaint();
            }
        })?;

        // Find new files
        let files_after: std::collections::HashSet<_> = std::fs::read_dir(&output_path)
            .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        let new_files: Vec<_> = files_after.difference(&files_before).cloned().collect();

        if new_files.is_empty() {
            return Err(format!("No output files created in {}", output_dir));
        }

        let mut vocal_path = String::new();
        let mut other_path = String::new();

        for file in &new_files {
            let name = file.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            // Check for instrumental first (more specific)
            if name.contains("instrumental") {
                other_path = file.to_string_lossy().to_string();
            } else if name.contains("vocal") {
                vocal_path = file.to_string_lossy().to_string();
            }
        }

        // If we only found 2 files and one is empty, assign by elimination
        if new_files.len() == 2 {
            if vocal_path.is_empty() && !other_path.is_empty() {
                for file in &new_files {
                    let path_str = file.to_string_lossy().to_string();
                    if path_str != other_path {
                        vocal_path = path_str;
                        break;
                    }
                }
            } else if other_path.is_empty() && !vocal_path.is_empty() {
                for file in &new_files {
                    let path_str = file.to_string_lossy().to_string();
                    if path_str != vocal_path {
                        other_path = path_str;
                        break;
                    }
                }
            }
        }

        if vocal_path.is_empty() || other_path.is_empty() {
            let file_names: Vec<_> = new_files.iter()
                .map(|f| f.file_name().unwrap_or_default().to_string_lossy().to_string())
                .collect();
            return Err(format!("Could not identify output files: {:?}", file_names));
        }

        Ok((vocal_path, other_path))
    }

    fn run_rvc_for_cover(
        job: &ConversionJob,
        input: &str,
        output: &str,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
        progress_min: f32,
        progress_max: f32,
    ) -> Result<(), String> {
        run_streaming(job.command(input, output), "Voice conversion", |line| {
            if let Some(raw_pct) = parse_progress_percent(line) {
                *progress_percent.lock().unwrap() = progress_min + (raw_pct / 100.0) * (progress_max - progress_min);
                *progress_detail.lock().unwrap() = "Converting voice...".to_string();
                ctx.request_repaint();
            }
        })
    }

}

// ═══════════════════════════════════════════════════════════════════════════
// SEPARATE TAB
// ═══════════════════════════════════════════════════════════════════════════

impl RvcApp {
    fn draw_separate_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_processing = *self.is_processing.lock().unwrap();
        let files = self.separated_files.lock().unwrap().clone();
        let has_output = !files.is_empty();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);

                // Drop zone for input
                let drop_zone_height = if self.sep_input_path.is_empty() { 64.0 } else { 44.0 };
                let (drop_rect, drop_response) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), drop_zone_height),
                    egui::Sense::click()
                );

                if ui.is_rect_visible(drop_rect) {
                    let painter = ui.painter();
                    let is_hovered = drop_response.hovered();

                    // Only show box styling when no file selected
                    if self.sep_input_path.is_empty() {
                        let bg = if is_hovered { theme::BG_HOVER } else { theme::BG_RECESSED };
                        let border = if is_hovered { theme::ACCENT } else { theme::BORDER };

                        painter.rect_filled(drop_rect, Rounding::same(8.0), bg);
                        painter.rect_stroke(drop_rect, Rounding::same(8.0), Stroke::new(1.0_f32, border));

                        painter.text(
                            drop_rect.center() - Vec2::new(0.0, 8.0),
                            egui::Align2::CENTER_CENTER,
                            "Drop audio file or click to browse",
                            FontId::new(13.0, FontFamily::Proportional),
                            theme::TEXT_SECONDARY,
                        );
                        painter.text(
                            drop_rect.center() + Vec2::new(0.0, 10.0),
                            egui::Align2::CENTER_CENTER,
                            "WAV · MP3 · FLAC · M4A",
                            FontId::new(11.0, FontFamily::Proportional),
                            theme::TEXT_MUTED,
                        );
                    } else {
                        // Light file name display - no box, just filename centered
                        let filename = std::path::Path::new(&self.sep_input_path)
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| self.sep_input_path.clone());
                        painter.text(
                            drop_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            &filename,
                            FontId::new(14.0, FontFamily::Proportional),
                            theme::TEXT_SECONDARY,  // Medium weight appearance
                        );

                        // Small "change" hint on hover
                        if is_hovered {
                            painter.text(
                                drop_rect.center() + Vec2::new(0.0, 16.0),
                                egui::Align2::CENTER_CENTER,
                                "click to change",
                                FontId::new(10.0, FontFamily::Proportional),
                                theme::TEXT_MUTED,
                            );
                        }
                    }
                }

                if drop_response.clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                        .pick_file()
                    {
                        self.sep_input_path = path.to_string_lossy().to_string();
                    }
                }

                if drop_response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }

                ui.add_space(16.0);

                // Separation mode card
                self.card_frame().show(ui, |ui| {
                    self.section_header(ui, "SEPARATION MODE");

                    ui.add_space(4.0);

                    for mode in [SeparationMode::VocalInstrumental, SeparationMode::LeadBgv, SeparationMode::LeadFromAll] {
                        if mode_option_card(ui, mode.label(), mode.description(), self.sep_mode == mode, theme::CORAL) {
                            self.sep_mode = mode;
                        }
                        ui.add_space(6.0);
                    }

                    ui.add_space(12.0);
                    self.section_header(ui, "QUALITY");

                    ui.horizontal(|ui| {
                        if pill_button(ui, "⚡ Fast", self.sep_quality == "fast") {
                            self.sep_quality = "fast".to_string();
                        }
                        ui.add_space(8.0);
                        if pill_button(ui, "✨ Best", self.sep_quality == "best") {
                            self.sep_quality = "best".to_string();
                        }
                    });
                });

                ui.add_space(20.0);

                // Action button - full width
                let blocker = self.env.separation_blocker();
                let can_separate = !self.sep_input_path.is_empty() && !is_processing && blocker.is_none();
                let sep_btn_width = ui.available_width();
                if tactile_button_large(ui, "Start Separation", theme::CORAL, sep_btn_width, can_separate).clicked() {
                    self.start_separation(ctx.clone());
                }
                if let Some(reason) = blocker {
                    self.draw_blocker_note(ui, &reason);
                }

                // Output files
                if has_output {
                    ui.add_space(32.0);

                    // Extract song title from input path
                    let song_title = std::path::Path::new(&self.sep_input_path)
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "Output".to_string());

                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("Output — {}", song_title))
                            .font(FontId::new(16.0, FontFamily::Proportional))
                            .color(theme::TEXT_PRIMARY));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(!is_processing, egui::Button::new(
                                RichText::new("Export All")
                                    .font(FontId::new(12.0, FontFamily::Proportional))
                                    .color(theme::TEXT_PRIMARY)
                            ).fill(theme::BG_ELEVATED).rounding(Rounding::same(6.0))).clicked() {
                                if let Some(folder) = rfd::FileDialog::new().set_directory(self.output_dir_for_dialogs()).pick_folder() {
                                    // Export with clean filenames; report any file that failed
                                    let mut failures = Vec::new();
                                    for file in &files {
                                        let clean_name = format!("{} - {}.wav", song_title, file.label);
                                        if let Err(e) = std::fs::copy(&file.path, folder.join(&clean_name)) {
                                            failures.push(format!("{} ({})", clean_name, e));
                                        }
                                    }
                                    *self.status.lock().unwrap() = if failures.is_empty() {
                                        format!("Exported {} stems to {}", files.len(), folder.display())
                                    } else {
                                        format!("Error: could not export {}", failures.join(", "))
                                    };
                                    let _ = Command::new("open").arg(&folder).spawn();
                                }
                            }
                        });
                    });

                    ui.add_space(12.0);

                    let playing_idx = self.playing_file;
                    let playback_pos = self.get_playback_position();
                    let seek_pos = self.seek_position;

                    for (idx, file) in files.iter().enumerate() {
                        self.draw_output_file(ui, ctx, idx, file, playing_idx, playback_pos, seek_pos, false);  // No combine for separation output
                        ui.add_space(8.0);
                    }
                }

                ui.add_space(20.0);
            });
    }
    
    fn draw_output_file(&mut self, ui: &mut egui::Ui, _ctx: &egui::Context, idx: usize, file: &OutputFile, playing_idx: Option<usize>, playback_pos: f32, current_seek_pos: f32, show_combine: bool) {
        // Check if actually playing (not just selected and paused)
        let is_this_file = playing_idx == Some(idx);
        let is_playing = is_this_file && !self.is_paused;

        // Determine the display position (seek position if paused, playback if playing)
        let display_pos = if is_playing {
            playback_pos
        } else if is_this_file {
            current_seek_pos
        } else {
            0.0
        };

        egui::Frame::none()
            .fill(theme::BG_SECONDARY)
            .rounding(Rounding::same(12.0))
            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
            .inner_margin(egui::Margin::same(14.0))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    // Left side: Play button (vertically centered)
                    ui.allocate_ui_with_layout(
                        Vec2::new(44.0, 70.0),
                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            let btn_size = Vec2::splat(44.0);
                            let (response, painter) = ui.allocate_painter(btn_size, egui::Sense::click());
                            let rect = response.rect;
                            let center = rect.center();

                            let bg = if response.hovered() { theme::ACCENT_HOVER } else { theme::ACCENT };
                            painter.circle_filled(center, 20.0, bg);

                            // Play/pause icon
                            if is_playing {
                                // Pause icon (two bars)
                                painter.rect_filled(
                                    egui::Rect::from_center_size(center - Vec2::new(5.0, 0.0), Vec2::new(4.0, 14.0)),
                                    Rounding::same(1.0),
                                    theme::TEXT_PRIMARY
                                );
                                painter.rect_filled(
                                    egui::Rect::from_center_size(center + Vec2::new(5.0, 0.0), Vec2::new(4.0, 14.0)),
                                    Rounding::same(1.0),
                                    theme::TEXT_PRIMARY
                                );
                            } else {
                                // Play icon (triangle)
                                let points = vec![
                                    Pos2::new(center.x - 5.0, center.y - 8.0),
                                    Pos2::new(center.x - 5.0, center.y + 8.0),
                                    Pos2::new(center.x + 8.0, center.y),
                                ];
                                painter.add(egui::Shape::convex_polygon(points, theme::TEXT_PRIMARY, Stroke::NONE));
                            }

                            if response.clicked() {
                                if is_playing {
                                    self.pause_playback();
                                } else {
                                    // Only resume from seek position if this was the file that was paused
                                    let start_pos = if is_this_file && self.is_paused {
                                        current_seek_pos
                                    } else {
                                        0.0
                                    };
                                    self.play_file_at(idx, start_pos);
                                }
                            }
                        }
                    );

                    ui.add_space(12.0);

                    // Calculate available width for waveform (leave room for buttons)
                    let button_section_width = 110.0;  // 100px buttons + 10px spacing
                    let waveform_section_width = ui.available_width() - button_section_width;

                    // Middle: Label and waveform (constrained width)
                    ui.allocate_ui_with_layout(
                        Vec2::new(waveform_section_width, 80.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                        // Label and duration only (no filename)
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&file.label)
                                .font(FontId::new(14.0, FontFamily::Proportional))
                                .color(theme::TEXT_PRIMARY));
                            ui.label(RichText::new(format!("{:.1}s", file.duration))
                                .font(FontId::new(12.0, FontFamily::Proportional))
                                .color(theme::TEXT_MUTED));
                        });

                        ui.add_space(8.0);

                        // Waveform - clickable for seeking
                        let waveform_height = 48.0;
                        let waveform_width = ui.available_width();
                        let (response, painter) = ui.allocate_painter(
                            Vec2::new(waveform_width, waveform_height),
                            egui::Sense::click()
                        );
                        let rect = response.rect;

                        // Background with rounded corners
                        painter.rect_filled(rect, Rounding::same(6.0), theme::WAVEFORM_BG);

                        // Draw waveform
                        if !file.waveform.is_empty() {
                            let samples_per_pixel = file.waveform.len() as f32 / rect.width();
                            let mid_y = rect.center().y;

                            // Progress overlay (played portion) - show for this file even when paused
                            let show_progress = is_this_file;
                            if show_progress && file.duration > 0.0 {
                                let progress = (display_pos / file.duration).clamp(0.0, 1.0);
                                let progress_width = progress * rect.width();
                                painter.rect_filled(
                                    egui::Rect::from_min_size(rect.min, Vec2::new(progress_width, rect.height())),
                                    Rounding::same(6.0),
                                    theme::ACCENT.linear_multiply(0.15)
                                );
                            }

                            for x in 0..(rect.width() as i32) {
                                let sample_idx = (x as f32 * samples_per_pixel) as usize;
                                if sample_idx < file.waveform.len() {
                                    let end_idx = ((x + 1) as f32 * samples_per_pixel) as usize;
                                    let max_amp = file.waveform[sample_idx..end_idx.min(file.waveform.len())]
                                        .iter()
                                        .map(|s| s.abs())
                                        .fold(0.0f32, |a, b| a.max(b));

                                    let height = max_amp * (waveform_height - 8.0);
                                    let px = rect.min.x + x as f32;

                                    // Different color for played vs unplayed portions
                                    let progress = if is_this_file && file.duration > 0.0 {
                                        (display_pos / file.duration).clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let color = if (x as f32 / rect.width()) < progress {
                                        theme::ACCENT
                                    } else {
                                        theme::WAVEFORM.linear_multiply(0.6)
                                    };

                                    painter.line_segment(
                                        [Pos2::new(px, mid_y - height / 2.0), Pos2::new(px, mid_y + height / 2.0)],
                                        Stroke::new(1.5_f32, color)
                                    );
                                }
                            }

                            // Playhead
                            if show_progress && file.duration > 0.0 {
                                let progress = (display_pos / file.duration).clamp(0.0, 1.0);
                                let playhead_x = rect.min.x + progress * rect.width();
                                painter.line_segment(
                                    [Pos2::new(playhead_x, rect.min.y + 2.0), Pos2::new(playhead_x, rect.max.y - 2.0)],
                                    Stroke::new(2.0_f32, theme::PLAYHEAD)
                                );
                            }
                        }

                        // Handle waveform click for seeking
                        if response.clicked() {
                            if let Some(pos) = response.interact_pointer_pos() {
                                let click_progress = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                                let seek_time = click_progress * file.duration;

                                if is_playing {
                                    // If playing, seek and continue playing
                                    self.seek_to(idx, seek_time);
                                } else {
                                    // If paused, just update the seek position (don't start playing)
                                    self.set_seek_position(idx, seek_time);
                                }
                            }
                        }

                        if response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                    });

                    ui.add_space(12.0);

                    // Right side: Action buttons (vertically centered, fixed width)
                    ui.allocate_ui_with_layout(
                        Vec2::new(100.0, 70.0),
                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            ui.vertical(|ui| {
                                // Export button - always shown, disabled while a job runs
                                let busy = *self.is_processing.lock().unwrap();
                                if ui.add_enabled(!busy, egui::Button::new(
                                    RichText::new("Export")
                                        .font(FontId::new(11.0, FontFamily::Proportional))
                                        .color(theme::TEXT_SECONDARY)
                                ).fill(theme::BG_ELEVATED).rounding(Rounding::same(6.0)).min_size(Vec2::new(90.0, 28.0))).clicked() {
                                    // Use song title + label for export filename
                                    let export_name = if !self.song_title.is_empty() {
                                        format!("{} - {}.wav", self.song_title, file.label)
                                    } else {
                                        format!("{}.wav", file.label.replace(" ", "_"))
                                    };
                                    if let Some(save_path) = rfd::FileDialog::new()
                                        .set_directory(self.output_dir_for_dialogs())
                                        .set_file_name(&export_name)
                                        .add_filter("WAV Audio", &["wav"])
                                        .save_file() {
                                        *self.status.lock().unwrap() = match std::fs::copy(&file.path, &save_path) {
                                            Ok(_) => format!("Exported to {}", save_path.display()),
                                            Err(e) => format!("Error: could not export {}: {}", file.label, e),
                                        };
                                    }
                                }

                                // Convert button - only for Lead Vocal
                                if file.label == "Lead Vocal" {
                                    ui.add_space(4.0);
                                    if ui.add(egui::Button::new(
                                        RichText::new("Convert")
                                            .font(FontId::new(11.0, FontFamily::Proportional))
                                            .color(Color32::WHITE)
                                    ).fill(theme::ACCENT).rounding(Rounding::same(6.0)).min_size(Vec2::new(90.0, 28.0))).clicked() {
                                        self.rvc_input_path = file.path.to_string_lossy().to_string();
                                        let stem = file.path.file_stem().unwrap_or_default().to_string_lossy();
                                        self.rvc_output_path = format!("{}/{}_converted.wav", self.temp_dir.display(), stem);
                                        self.tab = Tab::Convert;
                                    }
                                }

                                // Combine button - only for converted files
                                if show_combine {
                                    ui.add_space(4.0);
                                    if ui.add(egui::Button::new(
                                        RichText::new("Combine")
                                            .font(FontId::new(11.0, FontFamily::Proportional))
                                            .color(Color32::WHITE)
                                    ).fill(theme::ACCENT).rounding(Rounding::same(6.0)).min_size(Vec2::new(90.0, 28.0))).clicked() {
                                        // Set vocal path to converted file
                                        self.combine_vocal_path = file.path.to_string_lossy().to_string();
                                        // Auto-populate with separated stems
                                        self.combine_instrumental_path = self.last_instrumental_path.lock().unwrap().clone();
                                        self.combine_bgv_path = self.last_bgv_path.lock().unwrap().clone();
                                        self.tab = Tab::Combine;
                                    }
                                }
                            });
                        }
                    );
                });
            });
    }
    
    fn start_separation(&mut self, ctx: egui::Context) {
        self.refresh_env();
        if let Some(reason) = self.env.separation_blocker() {
            *self.status.lock().unwrap() = format!("Error: {}", reason);
            return;
        }
        // A fresh folder per run: output detection diffs the folder, and the
        // tools name files deterministically, so re-running a song in a shared
        // folder would find "no new files".
        let run_dir = match self.begin_run(RunSlot::Separate, "separate") {
            Ok(dir) => dir,
            Err(e) => {
                *self.status.lock().unwrap() = format!("Error: {}", e);
                return;
            }
        };
        let input = self.sep_input_path.clone();
        let output_dir = run_dir.to_string_lossy().to_string();
        let temp_dir = run_dir;
        let mode = self.sep_mode;
        let quality = self.sep_quality.clone();

        // Extract and store clean song title
        self.song_title = std::path::Path::new(&input)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Untitled".to_string());

        let status = self.status.clone();
        let progress_stage = self.progress_stage.clone();
        let progress_detail = self.progress_detail.clone();
        let progress_percent = self.progress_percent.clone();
        let is_processing = self.is_processing.clone();
        let process_start_time = self.process_start_time.clone();
        let separated_files = self.separated_files.clone();
        let last_instrumental = self.last_instrumental_path.clone();
        let last_bgv = self.last_bgv_path.clone();

        // Clear previous stem paths
        *last_instrumental.lock().unwrap() = String::new();
        *last_bgv.lock().unwrap() = String::new();

        *is_processing.lock().unwrap() = true;
        *process_start_time.lock().unwrap() = Some(Instant::now());
        *status.lock().unwrap() = "Starting...".to_string();
        *progress_stage.lock().unwrap() = "Initializing...".to_string();
        *progress_detail.lock().unwrap() = String::new();
        *progress_percent.lock().unwrap() = 0.0;
        separated_files.lock().unwrap().clear();

        thread::spawn(move || {
            let result = match mode {
                SeparationMode::VocalInstrumental => {
                    Self::run_vocal_instrumental(&input, &output_dir, &quality, &progress_stage, &progress_detail, &progress_percent, &ctx)
                }
                SeparationMode::LeadBgv => {
                    Self::run_lead_bgv(&input, &output_dir, &progress_stage, &progress_detail, &progress_percent, &ctx)
                }
                SeparationMode::LeadFromAll => {
                    Self::run_lead_from_all(&input, &output_dir, &temp_dir, &quality, &progress_stage, &progress_detail, &progress_percent, &ctx)
                }
            };
            
            match result {
                Ok(files) => {
                    // Load waveforms
                    *progress_stage.lock().unwrap() = "Loading waveforms...".to_string();
                    *progress_percent.lock().unwrap() = 90.0;
                    ctx.request_repaint();

                    // Capture instrumental and BGV paths for auto-populating Combine
                    for (label, path) in &files {
                        let path_str = path.to_string_lossy().to_string();
                        match label.as_str() {
                            "Instrumental" => *last_instrumental.lock().unwrap() = path_str,
                            "Background Vocals" => *last_bgv.lock().unwrap() = path_str,
                            _ => {}
                        }
                    }

                    let output_files: Vec<OutputFile> = files.into_iter().map(|(label, path)| {
                        let (waveform, duration) = load_waveform(&path);
                        OutputFile { label, path, waveform, duration }
                    }).collect();

                    *separated_files.lock().unwrap() = output_files;
                    *status.lock().unwrap() = "✅ Separation complete!".to_string();
                }
                Err(e) => {
                    *status.lock().unwrap() = format!("❌ Error: {}", e);
                }
            }
            
            *progress_stage.lock().unwrap() = String::new();
            *progress_detail.lock().unwrap() = String::new();
            *progress_percent.lock().unwrap() = 0.0;
            *is_processing.lock().unwrap() = false;
            ctx.request_repaint();
        });
    }
    
    fn run_audio_separator(
        input: &str,
        output_dir: &str,
        model: &str,
        _progress_stage: &Arc<Mutex<String>>,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
        progress_min: f32,  // Progress range start (e.g., 0.0 for step 1, 50.0 for step 2)
        progress_max: f32,  // Progress range end (e.g., 45.0 for step 1, 90.0 for step 2)
    ) -> Result<(), String> {
        // Show loading message
        *progress_detail.lock().unwrap() = "Loading AI model...".to_string();
        *progress_percent.lock().unwrap() = progress_min;
        ctx.request_repaint();

        let mut cmd = audio_separator_command();
        cmd.arg(input)
            .arg("-m").arg(model)
            .arg("--output_dir").arg(output_dir)
            .arg("--output_format").arg("wav");

        // tqdm progress arrives as "  5%|█         | 10/200 [00:05<01:30]"
        run_streaming(cmd, "audio-separator", |line| {
            if let Some(raw_pct) = parse_progress_percent(line) {
                // Map 0-100% to progress_min-progress_max range
                *progress_percent.lock().unwrap() = progress_min + (raw_pct / 100.0) * (progress_max - progress_min);
                *progress_detail.lock().unwrap() = "Processing audio...".to_string();
            } else if line.contains("Loading") {
                *progress_detail.lock().unwrap() = "Loading model...".to_string();
            } else if line.contains("Separating") || line.contains("Processing") {
                *progress_detail.lock().unwrap() = "Separating audio...".to_string();
            } else if line.contains("Saving") || line.contains("Writing") {
                *progress_detail.lock().unwrap() = "Saving output files...".to_string();
                *progress_percent.lock().unwrap() = progress_max;
            } else {
                return;
            }
            ctx.request_repaint();
        })
    }
    
    fn run_vocal_instrumental(
        input: &str,
        output_dir: &str,
        quality: &str,
        progress_stage: &Arc<Mutex<String>>,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
    ) -> Result<Vec<(String, PathBuf)>, String> {
        let output_path = PathBuf::from(output_dir);
        let files_before: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        
        *progress_stage.lock().unwrap() = "Separating vocals from instrumental...".to_string();
        *progress_percent.lock().unwrap() = 10.0;
        
        // Roformer for best quality (2 stems: vocals, instrumental)
        // MDX-Net for fast quality (2 stems)
        let model = if quality == "best" { 
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt" 
        } else { 
            "UVR-MDX-NET-Inst_HQ_3.onnx" 
        };
        
        Self::run_audio_separator(input, output_dir, model, progress_stage, progress_detail, progress_percent, ctx, 5.0, 90.0)?;
        
        // Find new files
        let files_after: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        
        let new_files: Vec<_> = files_after.difference(&files_before).cloned().collect();
        
        let mut results = Vec::new();
        
        // Both Roformer and MDX-Net output: vocals, instrumental (2 stems)
        for path in new_files {
            let filename = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            if filename.ends_with(".wav") {
                // Roformer uses: _(vocals).wav, _(instrumental).wav
                // MDX-Net uses: _(Vocals).wav, _(Instrumental).wav or similar
                let label = if filename.contains("vocal") && !filename.contains("instrumental") {
                    "Vocals"
                } else if filename.contains("instrumental") {
                    "Instrumental"
                } else {
                    continue; // Skip unrecognized stems
                };
                results.push((label.to_string(), path));
            }
        }
        
        // Sort: Vocals first, then alphabetically
        results.sort_by(|a, b| {
            let order = |s: &str| match s {
                "Vocals" => 0,
                "Drums" => 1,
                "Bass" => 2,
                "Other" => 3,
                "Instrumental" => 4,
                _ => 5,
            };
            order(&a.0).cmp(&order(&b.0))
        });
        
        Ok(results)
    }
    
    fn run_lead_bgv(
        input: &str,
        output_dir: &str,
        progress_stage: &Arc<Mutex<String>>,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
    ) -> Result<Vec<(String, PathBuf)>, String> {
        let output_path = PathBuf::from(output_dir);
        let files_before: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        
        *progress_stage.lock().unwrap() = "Separating lead from background vocals...".to_string();

        // Use Mel-Band Roformer Karaoke model for lead/BGV separation (better quality)
        Self::run_audio_separator(input, output_dir, "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", progress_stage, progress_detail, progress_percent, ctx, 5.0, 90.0)?;
        
        let files_after: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        
        let new_files: Vec<_> = files_after.difference(&files_before).cloned().collect();
        
        let mut results = Vec::new();
        for path in new_files {
            let filename = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            if filename.ends_with(".wav") {
                // Karaoke Roformer: (vocals) = lead, (instrumental) = background vocals
                let label = if filename.contains("vocal") && !filename.contains("instrumental") {
                    "Lead Vocal"
                } else if filename.contains("instrumental") {
                    "Background Vocals"
                } else {
                    continue; // Skip unrecognized stems
                };
                results.push((label.to_string(), path));
            }
        }
        
        results.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(results)
    }
    
    fn run_lead_from_all(
        input: &str,
        output_dir: &str,
        temp_dir: &PathBuf,
        _quality: &str,
        progress_stage: &Arc<Mutex<String>>,
        progress_detail: &Arc<Mutex<String>>,
        progress_percent: &Arc<Mutex<f32>>,
        ctx: &egui::Context,
    ) -> Result<Vec<(String, PathBuf)>, String> {
        let output_path = PathBuf::from(output_dir);
        let temp_path_str = temp_dir.to_string_lossy().to_string();

        // === STEP 1: Vocal/Instrumental (to temp dir) ===
        let files_before_step1: HashSet<_> = std::fs::read_dir(temp_dir)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        *progress_stage.lock().unwrap() = "Step 1/2: Separating vocals from instrumental...".to_string();

        // Use Roformer for best quality vocal/instrumental separation
        let model1 = "model_bs_roformer_ep_317_sdr_12.9755.ckpt";

        // Output step 1 to temp directory (progress 5% to 45%)
        Self::run_audio_separator(input, &temp_path_str, model1, progress_stage, progress_detail, progress_percent, ctx, 5.0, 45.0)?;

        // Find files from step 1 in temp dir
        let files_after_step1: HashSet<_> = std::fs::read_dir(temp_dir)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        let step1_files: Vec<_> = files_after_step1.difference(&files_before_step1).cloned().collect();

        let mut vocals_path: Option<PathBuf> = None;
        let mut instrumental_path: Option<PathBuf> = None;

        for path in &step1_files {
            let filename = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            if filename.ends_with(".wav") {
                if filename.contains("vocal") && !filename.contains("instrumental") && !filename.contains("no_vocal") {
                    vocals_path = Some(path.clone());
                } else {
                    instrumental_path = Some(path.clone());
                }
            }
        }

        let vocals_file = vocals_path.clone().ok_or("Could not find vocals file from step 1")?;

        // === STEP 2: Lead/BGV from Vocals (to final output dir) ===
        let files_before_step2: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        *progress_stage.lock().unwrap() = "Step 2/2: Separating lead from background vocals...".to_string();

        // Output step 2 to final output directory (progress 50% to 90%)
        Self::run_audio_separator(
            vocals_file.to_string_lossy().as_ref(),
            output_dir,
            "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
            progress_stage,
            progress_detail,
            progress_percent,
            ctx,
            50.0,
            90.0
        )?;

        // Find files from step 2
        let files_after_step2: HashSet<_> = std::fs::read_dir(&output_path)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();

        let step2_files: Vec<_> = files_after_step2.difference(&files_before_step2).cloned().collect();

        let mut results = Vec::new();

        // Add step 2 outputs (lead vocal, background vocals)
        for path in step2_files {
            let filename = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            if filename.ends_with(".wav") {
                let label = if filename.contains("vocal") && !filename.contains("instrumental") {
                    "Lead Vocal"
                } else if filename.contains("instrumental") {
                    "Background Vocals"
                } else {
                    continue;
                };
                results.push((label.to_string(), path));
            }
        }

        // Move instrumental from temp to output dir
        if let Some(inst_temp_path) = instrumental_path {
            let inst_filename = inst_temp_path.file_name().unwrap_or_default();
            let inst_final_path = output_path.join(inst_filename);
            if std::fs::rename(&inst_temp_path, &inst_final_path).is_ok() {
                results.push(("Instrumental".to_string(), inst_final_path));
            } else if std::fs::copy(&inst_temp_path, &inst_final_path).is_ok() {
                let _ = std::fs::remove_file(&inst_temp_path);
                results.push(("Instrumental".to_string(), inst_final_path));
            }
        }

        // Clean up temp files (intermediate vocals file)
        if let Some(vocals_temp) = vocals_path {
            let _ = std::fs::remove_file(vocals_temp);
        }

        // Sort: Lead Vocal, Background Vocals, Instrumental
        results.sort_by(|a, b| {
            let order = |s: &str| match s {
                "Lead Vocal" => 0,
                "Background Vocals" => 1,
                "Instrumental" => 2,
                _ => 3,
            };
            order(&a.0).cmp(&order(&b.0))
        });

        Ok(results)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// CONVERT TAB
// ═══════════════════════════════════════════════════════════════════════════

impl RvcApp {
    fn draw_convert_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_processing = *self.is_processing.lock().unwrap();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);

                // Drop zone for input
                let drop_zone_height = if self.rvc_input_path.is_empty() { 64.0 } else { 44.0 };
                let (drop_rect, drop_response) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width(), drop_zone_height),
                    egui::Sense::click()
                );

                if ui.is_rect_visible(drop_rect) {
                    let painter = ui.painter();
                    let is_hovered = drop_response.hovered();

                    let bg = if is_hovered { theme::BG_HOVER } else { theme::BG_RECESSED };
                    let border = if is_hovered { theme::ACCENT } else { theme::BORDER };

                    painter.rect_filled(drop_rect, Rounding::same(8.0), bg);
                    painter.rect_stroke(drop_rect, Rounding::same(8.0), Stroke::new(1.0_f32, border));

                    if self.rvc_input_path.is_empty() {
                        painter.text(
                            drop_rect.center() - Vec2::new(0.0, 8.0),
                            egui::Align2::CENTER_CENTER,
                            "Drop vocal file or click to browse",
                            FontId::new(13.0, FontFamily::Proportional),
                            theme::TEXT_SECONDARY,
                        );
                        painter.text(
                            drop_rect.center() + Vec2::new(0.0, 10.0),
                            egui::Align2::CENTER_CENTER,
                            "WAV · MP3 · FLAC · M4A",
                            FontId::new(11.0, FontFamily::Proportional),
                            theme::TEXT_MUTED,
                        );
                    } else {
                        let display_name = if !self.song_title.is_empty() {
                            format!("{} - Lead Vocal", self.song_title)
                        } else {
                            std::path::Path::new(&self.rvc_input_path)
                                .file_stem()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| "Lead Vocal".to_string())
                        };
                        painter.text(
                            drop_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            &display_name,
                            FontId::new(13.0, FontFamily::Proportional),
                            theme::TEXT_PRIMARY,
                        );
                    }
                }

                if drop_response.clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                        .pick_file()
                    {
                        self.rvc_input_path = path.to_string_lossy().to_string();
                        // Auto-set output path in temp directory
                        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                        self.rvc_output_path = format!("{}/{}_converted.wav", self.temp_dir.display(), stem);
                    }
                }

                if drop_response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }

                ui.add_space(16.0);

                // Settings card (includes voice model and presets)
                self.card_frame().show(ui, |ui| {
                    self.section_header(ui, "SETTINGS");
                    ui.add_space(8.0);

                    // Two-column layout: Voice Model (left) | Presets (right)
                    let total_width = ui.available_width();
                    let row_height = 80.0; // Taller to fit preset descriptions
                    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(total_width, row_height), egui::Sense::hover());

                    // Left column: Voice Model
                    let left_rect = egui::Rect::from_min_size(row_rect.min, Vec2::new(total_width * 0.4, row_height));
                    let mut left_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect).layout(egui::Layout::top_down(egui::Align::LEFT)));

                    left_ui.label(RichText::new("Voice Model")
                        .font(FontId::new(11.0, FontFamily::Proportional))
                        .color(theme::TEXT_LABEL)
                        .strong());
                    left_ui.add_space(8.0);

                    // Voice model: user-chosen .pth or .onnx (nothing is selected by default)
                    let model_display = self.voice_model_button_label();
                    let model_tooltip = {
                        let vm = self.settings.voice_model();
                        if vm.is_empty() {
                            "No voice model selected. Conversion stays disabled until you choose one.".to_string()
                        } else {
                            let show = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".into());
                            format!("ONNX: {}\nPTH: {}\nIndex: {}\nClick to choose a different model.", show(&vm.onnx), show(&vm.pth), show(&vm.index))
                        }
                    };
                    let mut should_browse_model = false;
                    if left_ui.add(egui::Button::new(
                        RichText::new(&model_display)
                            .font(FontId::new(12.0, FontFamily::Proportional))
                            .color(theme::TEXT_PRIMARY)
                    ).fill(theme::BG_ELEVATED).rounding(Rounding::same(4.0)).min_size(Vec2::new(0.0, 32.0)))
                        .on_hover_text(model_tooltip)
                        .clicked() {
                        should_browse_model = true;
                    }
                    if should_browse_model {
                        self.choose_voice_model();
                    }

                    // Right column: Presets
                    let right_rect = egui::Rect::from_min_size(
                        egui::pos2(row_rect.min.x + total_width * 0.4, row_rect.min.y),
                        Vec2::new(total_width * 0.6, row_height)
                    );
                    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect).layout(egui::Layout::top_down(egui::Align::LEFT)));

                    right_ui.label(RichText::new("Presets")
                        .font(FontId::new(12.0, FontFamily::Proportional))
                        .color(theme::TEXT_SECONDARY));
                    right_ui.add_space(8.0);

                    // Determine which preset is active (all presets leave protect at 0.5, i.e. off)
                    let is_subtle = (self.index_rate - 0.2).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;
                    let is_balanced = (self.index_rate - 0.4).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;
                    let is_heavy = (self.index_rate - 0.7).abs() < 0.05 && (self.protect - 0.5).abs() < 0.05;

                    // Presets with descriptions: (label, description, selected, index_rate, protect)
                    let presets = [
                        ("Subtle", "May miss voice qualities", is_subtle, 0.2, 0.5),
                        ("Balanced", "Recommended", is_balanced, 0.4, 0.5),
                        ("Heavy", "May sound artificial", is_heavy, 0.7, 0.5),
                    ];

                    right_ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for (label, desc, selected, rate, prot) in presets {
                            let fill = if selected { theme::ACCENT } else { theme::BG_ELEVATED };
                            let text_color = if selected { Color32::WHITE } else { theme::TEXT_SECONDARY };

                            // Custom button with two lines
                            let btn_width = 130.0;
                            let btn_height = 48.0;
                            let (btn_rect, response) = ui.allocate_exact_size(Vec2::new(btn_width, btn_height), egui::Sense::click());

                            if ui.is_rect_visible(btn_rect) {
                                let painter = ui.painter();
                                painter.rect_filled(btn_rect, Rounding::same(6.0), fill);

                                // Main label
                                painter.text(
                                    egui::pos2(btn_rect.center().x, btn_rect.min.y + 16.0),
                                    egui::Align2::CENTER_CENTER,
                                    label,
                                    FontId::new(12.0, FontFamily::Proportional),
                                    text_color,
                                );

                                // Description (smaller, muted)
                                let desc_color = if selected { Color32::from_rgba_unmultiplied(255, 255, 255, 180) } else { theme::TEXT_MUTED };
                                painter.text(
                                    egui::pos2(btn_rect.center().x, btn_rect.min.y + 34.0),
                                    egui::Align2::CENTER_CENTER,
                                    desc,
                                    FontId::new(9.0, FontFamily::Proportional),
                                    desc_color,
                                );
                            }

                            if response.clicked() {
                                self.index_rate = rate;
                                self.protect = prot;
                            }

                            if response.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                        }
                    });

                    ui.add_space(16.0);

                    // Advanced section (collapsible)
                    let arrow = if self.show_advanced { "v" } else { ">" };
                    ui.horizontal(|ui| {
                        if ui.add(egui::Label::new(
                            RichText::new(format!("{} Advanced", arrow))
                                .font(FontId::new(12.0, FontFamily::Proportional))
                                .color(theme::TEXT_MUTED)
                        ).sense(egui::Sense::click())).clicked() {
                            self.show_advanced = !self.show_advanced;
                        }
                    });

                    if self.show_advanced {
                        ui.add_space(12.0);

                        egui::Frame::none()
                            .fill(theme::BG_ELEVATED)
                            .rounding(Rounding::same(8.0))
                            .inner_margin(egui::Margin::same(16.0))
                            .show(ui, |ui| {
                                let slider_width = ui.available_width();

                                // Pitch Shift
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Pitch Shift")
                                        .font(FontId::new(12.0, FontFamily::Proportional))
                                        .color(theme::TEXT_SECONDARY));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let sign = if self.pitch >= 0 { "+" } else { "" };
                                        ui.label(RichText::new(format!("{}{} semitones", sign, self.pitch))
                                            .font(FontId::new(12.0, FontFamily::Proportional))
                                            .color(theme::TEXT_PRIMARY));
                                    });
                                });
                                ui.add_space(8.0);

                                let (rect, response) = ui.allocate_exact_size(Vec2::new(slider_width, 24.0), egui::Sense::click_and_drag());
                                if ui.is_rect_visible(rect) {
                                    let painter = ui.painter();
                                    let track_rect = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width() - 20.0, 6.0));
                                    painter.rect_filled(track_rect, Rounding::same(3.0), theme::BG_SECONDARY);

                                    let center_x = track_rect.center().x;
                                    let normalized = (self.pitch as f32 + 24.0) / 48.0;
                                    let handle_x = track_rect.left() + normalized * track_rect.width();

                                    let fill_rect = if self.pitch >= 0 {
                                        egui::Rect::from_min_max(egui::pos2(center_x, track_rect.top()), egui::pos2(handle_x, track_rect.bottom()))
                                    } else {
                                        egui::Rect::from_min_max(egui::pos2(handle_x, track_rect.top()), egui::pos2(center_x, track_rect.bottom()))
                                    };
                                    painter.rect_filled(fill_rect, Rounding::same(3.0), theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 10.0, theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 6.0, Color32::WHITE);

                                    if response.dragged() || response.clicked() {
                                        if let Some(pos) = response.interact_pointer_pos() {
                                            let rel_x = ((pos.x - track_rect.left()) / track_rect.width()).clamp(0.0, 1.0);
                                            self.pitch = ((rel_x * 48.0) - 24.0).round() as i32;
                                        }
                                    }
                                }

                                ui.add_space(16.0);

                                // Voice Blend
                                ui.label(RichText::new("Voice Blend")
                                    .font(FontId::new(12.0, FontFamily::Proportional))
                                    .color(theme::TEXT_SECONDARY));
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Original Voice")
                                        .font(FontId::new(11.0, FontFamily::Proportional))
                                        .color(theme::TEXT_MUTED));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(RichText::new("New Voice")
                                            .font(FontId::new(11.0, FontFamily::Proportional))
                                            .color(theme::TEXT_MUTED));
                                    });
                                });
                                ui.add_space(8.0);

                                let (rect, response) = ui.allocate_exact_size(Vec2::new(slider_width, 24.0), egui::Sense::click_and_drag());
                                if ui.is_rect_visible(rect) {
                                    let painter = ui.painter();
                                    let track_rect = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width() - 20.0, 6.0));
                                    painter.rect_filled(track_rect, Rounding::same(3.0), theme::BG_SECONDARY);

                                    let handle_x = track_rect.left() + self.index_rate * track_rect.width();
                                    let fill_rect = egui::Rect::from_min_max(track_rect.left_top(), egui::pos2(handle_x, track_rect.bottom()));
                                    painter.rect_filled(fill_rect, Rounding::same(3.0), theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 10.0, theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 6.0, Color32::WHITE);

                                    if response.dragged() || response.clicked() {
                                        if let Some(pos) = response.interact_pointer_pos() {
                                            self.index_rate = ((pos.x - track_rect.left()) / track_rect.width()).clamp(0.0, 1.0);
                                        }
                                    }
                                }

                                ui.add_space(16.0);

                                // Audio Cleanup and Pitch Detection exist only in rvc-cli;
                                // rvc-fast always uses RMVPE and has no cleanup pass.
                                let cli_engine = self.settings.engine == config::Engine::RvcCli;
                                if !cli_engine {
                                    ui.label(RichText::new("Audio Cleanup and Pitch Detection: rvc-cli engine only (Settings)")
                                        .font(FontId::new(10.0, FontFamily::Proportional))
                                        .color(theme::TEXT_MUTED));
                                    ui.add_space(6.0);
                                }
                                ui.add_enabled_ui(cli_engine, |ui| {
                                    // Audio Cleanup
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.clean_audio, "");
                                        ui.label(RichText::new("Audio Cleanup")
                                            .font(FontId::new(12.0, FontFamily::Proportional))
                                            .color(theme::TEXT_SECONDARY));
                                    });

                                    if self.clean_audio {
                                        ui.add_space(8.0);
                                        ui.horizontal(|ui| {
                                            ui.add_space(28.0);
                                            ui.label(RichText::new("Subtle")
                                                .font(FontId::new(11.0, FontFamily::Proportional))
                                                .color(theme::TEXT_MUTED));
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(RichText::new("Strong")
                                                    .font(FontId::new(11.0, FontFamily::Proportional))
                                                    .color(theme::TEXT_MUTED));
                                            });
                                        });
                                        ui.add_space(4.0);

                                        ui.horizontal(|ui| {
                                            ui.add_space(28.0);
                                            let avail = ui.available_width();
                                            let (rect, response) = ui.allocate_exact_size(Vec2::new(avail, 24.0), egui::Sense::click_and_drag());

                                            if ui.is_rect_visible(rect) {
                                                let painter = ui.painter();
                                                let track_rect = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width() - 20.0, 6.0));
                                                painter.rect_filled(track_rect, Rounding::same(3.0), theme::BG_SECONDARY);

                                                let handle_x = track_rect.left() + self.clean_strength * track_rect.width();
                                                let fill_rect = egui::Rect::from_min_max(track_rect.left_top(), egui::pos2(handle_x, track_rect.bottom()));
                                                painter.rect_filled(fill_rect, Rounding::same(3.0), theme::ACCENT);
                                                painter.circle_filled(egui::pos2(handle_x, rect.center().y), 10.0, theme::ACCENT);
                                                painter.circle_filled(egui::pos2(handle_x, rect.center().y), 6.0, Color32::WHITE);

                                                if response.dragged() || response.clicked() {
                                                    if let Some(pos) = response.interact_pointer_pos() {
                                                        self.clean_strength = ((pos.x - track_rect.left()) / track_rect.width()).clamp(0.0, 1.0);
                                                    }
                                                }
                                            }
                                        });
                                    }

                                    ui.add_space(16.0);

                                    // Pitch Detection (F0 Method)
                                    ui.label(RichText::new("Pitch Detection")
                                        .font(FontId::new(12.0, FontFamily::Proportional))
                                        .color(theme::TEXT_SECONDARY));
                                    ui.add_space(6.0);

                                    let display_name = match self.f0_method.as_str() {
                                        "rmvpe" => "Best Quality",
                                        "crepe" => "Balanced",
                                        "crepe-tiny" => "Fastest",
                                        _ => &self.f0_method,
                                    };

                                    egui::ComboBox::from_id_salt("f0m")
                                        .selected_text(display_name)
                                        .width(ui.available_width() - 8.0)
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut self.f0_method, "rmvpe".to_string(), "Best Quality");
                                            ui.selectable_value(&mut self.f0_method, "crepe".to_string(), "Balanced");
                                            ui.selectable_value(&mut self.f0_method, "crepe-tiny".to_string(), "Fastest");
                                        });

                                });
                                ui.add_space(16.0);

                                // Clarity (protect) slider
                                ui.label(RichText::new("Clarity")
                                    .font(FontId::new(12.0, FontFamily::Proportional))
                                    .color(theme::TEXT_SECONDARY));
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Smooth")
                                        .font(FontId::new(11.0, FontFamily::Proportional))
                                        .color(theme::TEXT_MUTED));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(RichText::new("Crisp")
                                            .font(FontId::new(11.0, FontFamily::Proportional))
                                            .color(theme::TEXT_MUTED));
                                    });
                                });
                                ui.add_space(8.0);

                                let avail = ui.available_width();
                                let (rect, response) = ui.allocate_exact_size(Vec2::new(avail, 24.0), egui::Sense::click_and_drag());

                                if ui.is_rect_visible(rect) {
                                    let painter = ui.painter();
                                    let track_rect = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width() - 20.0, 6.0));
                                    painter.rect_filled(track_rect, Rounding::same(3.0), theme::BG_SECONDARY);

                                    let normalized = self.protect / 0.5;
                                    let handle_x = track_rect.left() + normalized * track_rect.width();
                                    let fill_rect = egui::Rect::from_min_max(track_rect.left_top(), egui::pos2(handle_x, track_rect.bottom()));
                                    painter.rect_filled(fill_rect, Rounding::same(3.0), theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 10.0, theme::ACCENT);
                                    painter.circle_filled(egui::pos2(handle_x, rect.center().y), 6.0, Color32::WHITE);

                                    if response.dragged() || response.clicked() {
                                        if let Some(pos) = response.interact_pointer_pos() {
                                            let rel = ((pos.x - track_rect.left()) / track_rect.width()).clamp(0.0, 1.0);
                                            self.protect = rel * 0.5;
                                        }
                                    }
                                }
                            });
                    }
                });

                ui.add_space(24.0);

                // Convert button - full width
                let blocker = self.env.conversion_blocker(&self.settings);
                let can_convert = !self.rvc_input_path.is_empty() && !is_processing && blocker.is_none();
                let convert_btn_width = ui.available_width();
                if tactile_button_large(ui, "Convert", theme::BLUE, convert_btn_width, can_convert).clicked() {
                    self.start_conversion(ctx.clone());
                }
                if let Some(reason) = blocker {
                    self.draw_blocker_note(ui, &reason);
                }

                // Output section - use draw_output_file for consistent styling
                let converted = self.converted_file.lock().unwrap().clone();
                if let Some(file) = converted {
                    ui.add_space(32.0);

                    // Use stored song title or extract from input
                    let title = if !self.song_title.is_empty() {
                        self.song_title.clone()
                    } else {
                        std::path::Path::new(&self.rvc_input_path)
                            .file_stem()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "Output".to_string())
                    };

                    // Get clean model name
                    let model_name = self.voice_model_name();

                    ui.label(RichText::new(format!("Output — {} ({})", title, model_name))
                        .font(FontId::new(16.0, FontFamily::Proportional))
                        .color(theme::TEXT_PRIMARY));

                    ui.add_space(12.0);

                    let playing_idx = self.playing_file;
                    let playback_pos = self.get_playback_position();
                    let seek_pos = self.seek_position;

                    // Use index 1000 to avoid conflict with separated files
                    self.draw_output_file(ui, ctx, 1000, &file, playing_idx, playback_pos, seek_pos, true);  // show_combine = true for converted
                }

                ui.add_space(20.0);
            });
    }
    
    fn start_conversion(&mut self, ctx: egui::Context) {
        self.refresh_env();
        let job = match self.conversion_job() {
            Ok(job) => job,
            Err(reason) => {
                *self.status.lock().unwrap() = format!("Error: {}", reason);
                return;
            }
        };
        let use_fast = matches!(job.engine, EngineCommand::Fast { .. });

        let run_dir = match self.begin_run(RunSlot::Convert, "convert") {
            Ok(dir) => dir,
            Err(e) => {
                *self.status.lock().unwrap() = format!("Error: {}", e);
                return;
            }
        };
        let stem = std::path::Path::new(&self.rvc_input_path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "vocal".to_string());
        self.rvc_output_path = run_dir.join(format!("{}_converted.wav", stem)).to_string_lossy().to_string();

        let input = self.rvc_input_path.clone();
        let output = self.rvc_output_path.clone();

        let status = self.status.clone();
        let progress_stage = self.progress_stage.clone();
        let progress_detail = self.progress_detail.clone();
        let progress_percent = self.progress_percent.clone();
        let is_processing = self.is_processing.clone();
        let process_start_time = self.process_start_time.clone();
        let converted_file = self.converted_file.clone();

        *is_processing.lock().unwrap() = true;
        *process_start_time.lock().unwrap() = Some(Instant::now());
        *progress_stage.lock().unwrap() = if use_fast {
            "Converting voice (fast mode)...".to_string()
        } else {
            "Converting voice (this may take a while)...".to_string()
        };
        *progress_detail.lock().unwrap() = "Loading voice model...".to_string();
        *progress_percent.lock().unwrap() = 5.0;
        *converted_file.lock().unwrap() = None;

        thread::spawn(move || {
            let result = run_streaming(job.command(&input, &output), "Voice conversion", |line| {
                let (detail, pct) = if let Some(raw_pct) = parse_progress_percent(line) {
                    // Scale to 10-85% range
                    ("Converting voice...", Some(10.0 + (raw_pct / 100.0) * 75.0))
                } else if line.contains("Loading") || line.contains("loading") || line.contains("Warming") {
                    ("Loading voice model...", Some(10.0))
                } else if line.contains("Pitch") || line.contains("pitch") || line.contains("f0") || line.contains("F0") {
                    ("Analyzing pitch...", Some(40.0))
                } else if line.contains("inference") || line.contains("Inference") || line.contains("Converting") {
                    ("Applying new voice...", Some(60.0))
                } else if line.contains("Converted") || line.contains("successfully") {
                    ("Saving output...", Some(85.0))
                } else {
                    return;
                };
                *progress_detail.lock().unwrap() = detail.to_string();
                if let Some(pct) = pct {
                    *progress_percent.lock().unwrap() = pct;
                }
                ctx.request_repaint();
            });

            match result {
                Ok(()) => {
                    *status.lock().unwrap() = "✅ Conversion complete!".to_string();

                    // Load waveform and store output file
                    *progress_stage.lock().unwrap() = "Loading waveform...".to_string();
                    *progress_detail.lock().unwrap() = String::new();
                    *progress_percent.lock().unwrap() = 90.0;
                    ctx.request_repaint();

                    let output_path = PathBuf::from(&output);
                    let (waveform, duration) = load_waveform(&output_path);
                    *converted_file.lock().unwrap() = Some(OutputFile {
                        label: "Lead Vocal (Converted)".to_string(),
                        path: output_path,
                        waveform,
                        duration,
                    });
                }
                Err(e) => {
                    *status.lock().unwrap() = format!("❌ {}", e);
                }
            }

            *progress_stage.lock().unwrap() = String::new();
            *progress_detail.lock().unwrap() = String::new();
            *progress_percent.lock().unwrap() = 0.0;
            *is_processing.lock().unwrap() = false;
            ctx.request_repaint();
        });
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// COMBINE TAB
// ═══════════════════════════════════════════════════════════════════════════

impl RvcApp {
    fn draw_combine_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, is_hovering: bool) {
        let is_processing = *self.is_processing.lock().unwrap();

        let next_slot = if self.combine_vocal_path.is_empty() {
            "Vocal"
        } else if self.combine_instrumental_path.is_empty() {
            "Instrumental"
        } else if self.combine_bgv_path.is_empty() {
            "BGV"
        } else {
            "Vocal"
        };

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);

                if is_hovering {
                    ui.label(RichText::new(format!("→ Drop into: {}", next_slot))
                        .font(FontId::new(13.0, FontFamily::Proportional))
                        .color(theme::ACCENT));
                    ui.add_space(8.0);
                }

                // Stems card
                self.card_frame().show(ui, |ui| {
                    self.section_header(ui, "AUDIO STEMS");

                    // Helper for stem rows
                    let draw_stem_row = |ui: &mut egui::Ui, label: &str, path: &mut String, vol: &mut f32, highlighted: bool, optional: bool| {
                        let border_color = if highlighted { theme::ACCENT } else { theme::BORDER_SUBTLE };

                        egui::Frame::none()
                            .fill(theme::BG_ELEVATED)
                            .rounding(Rounding::same(10.0))
                            .stroke(Stroke::new(if highlighted { 2.0 } else { 1.0_f32 }, border_color))
                            .inner_margin(egui::Margin::symmetric(14.0, 12.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.label(RichText::new(label)
                                            .font(FontId::new(13.0, FontFamily::Proportional))
                                            .color(theme::TEXT_PRIMARY));
                                        if optional {
                                            ui.label(RichText::new("optional")
                                                .font(FontId::new(10.0, FontFamily::Proportional))
                                                .color(theme::TEXT_MUTED));
                                        }
                                    });

                                    ui.add_space(16.0);

                                    egui::Frame::none()
                                        .fill(theme::BG_SECONDARY)
                                        .rounding(Rounding::same(6.0))
                                        .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                                        .show(ui, |ui| {
                                            ui.add(egui::TextEdit::singleline(path)
                                                .hint_text(RichText::new("Drop file here...").color(theme::TEXT_MUTED))
                                                .desired_width(300.0)
                                                .frame(false)
                                                .text_color(theme::TEXT_PRIMARY));
                                        });

                                    ui.add_space(16.0);

                                    ui.label(RichText::new("Vol")
                                        .font(FontId::new(11.0, FontFamily::Proportional))
                                        .color(theme::TEXT_MUTED));
                                    ui.add(egui::Slider::new(vol, 0.0..=2.0)
                                        .show_value(true)
                                        .fixed_decimals(2));
                                });
                            });
                    };

                    let highlight_vocal = is_hovering && next_slot == "Vocal";
                    let highlight_inst = is_hovering && next_slot == "Instrumental";
                    let highlight_bgv = is_hovering && next_slot == "BGV";

                    draw_stem_row(ui, "Vocal", &mut self.combine_vocal_path, &mut self.combine_vocal_vol, highlight_vocal, false);
                    ui.add_space(8.0);
                    draw_stem_row(ui, "Instrumental", &mut self.combine_instrumental_path, &mut self.combine_instrumental_vol, highlight_inst, false);
                    ui.add_space(8.0);
                    draw_stem_row(ui, "Background Vocals", &mut self.combine_bgv_path, &mut self.combine_bgv_vol, highlight_bgv, true);
                });

                // Quick load from separated files
                let separated = self.separated_files.lock().unwrap().clone();
                if !separated.is_empty() {
                    ui.add_space(16.0);

                    self.card_frame().show(ui, |ui| {
                        self.section_header(ui, "QUICK LOAD FROM SEPARATED FILES");

                        ui.horizontal_wrapped(|ui| {
                            for file in separated.iter() {
                                if ui.add(egui::Button::new(
                                    RichText::new(format!("+ {}", file.label))
                                        .font(FontId::new(12.0, FontFamily::Proportional))
                                        .color(theme::TEXT_PRIMARY)
                                )
                                .fill(theme::BG_ELEVATED)
                                .rounding(Rounding::same(8.0))).clicked() {
                                    let path = file.path.to_string_lossy().to_string();
                                    match file.label.as_str() {
                                        "Vocals" | "Lead Vocal" => self.combine_vocal_path = path,
                                        "Instrumental" => self.combine_instrumental_path = path,
                                        "Background Vocals" => self.combine_bgv_path = path,
                                        _ => {}
                                    }
                                }
                                ui.add_space(4.0);
                            }
                        });
                    });
                }

                ui.add_space(24.0);

                // Combine button - full width when can combine, otherwise show help text
                let can_combine = !self.combine_vocal_path.is_empty()
                    && !self.combine_instrumental_path.is_empty();

                if can_combine || is_processing {
                    let blocker = self.env.ffmpeg_blocker();
                    let combine_btn_width = ui.available_width();
                    if tactile_button_large(ui, "Combine", theme::GREEN, combine_btn_width, !is_processing && can_combine && blocker.is_none()).clicked() {
                        self.run_combine(ctx);
                    }
                    if let Some(reason) = blocker {
                        self.draw_blocker_note(ui, &reason);
                    }
                } else {
                    ui.label(RichText::new("Add vocal and instrumental files to continue")
                        .font(FontId::new(12.0, FontFamily::Proportional))
                        .color(theme::TEXT_MUTED));
                }

                // Output section - use draw_output_file for consistent styling
                let combined = self.combined_file.lock().unwrap().clone();
                if let Some(file) = combined {
                    ui.add_space(32.0);

                    // Get model name for header
                    let model_name = self.voice_model_name();

                    let title = if !self.song_title.is_empty() {
                        self.song_title.clone()
                    } else {
                        "Song".to_string()
                    };

                    ui.label(RichText::new(format!("Output — {} (Full Mix with {} vocals)", title, model_name))
                        .font(FontId::new(16.0, FontFamily::Proportional))
                        .color(theme::TEXT_PRIMARY));

                    ui.add_space(12.0);

                    let playing_idx = self.playing_file;
                    let playback_pos = self.get_playback_position();
                    let seek_pos = self.seek_position;

                    // Use index 2000 to avoid conflict with other files
                    self.draw_output_file(ui, ctx, 2000, &file, playing_idx, playback_pos, seek_pos, false);
                }

                ui.add_space(20.0);
            });
    }

    fn run_combine(&mut self, ctx: &egui::Context) {
        self.refresh_env();
        if let Some(reason) = self.env.ffmpeg_blocker() {
            *self.status.lock().unwrap() = format!("Error: {}", reason);
            return;
        }
        let run_dir = match self.begin_run(RunSlot::Combine, "combine") {
            Ok(dir) => dir,
            Err(e) => {
                *self.status.lock().unwrap() = format!("Error: {}", e);
                return;
            }
        };
        self.combine_output_path = run_dir.join("combined_mix.wav").to_string_lossy().to_string();
        let vocal = self.combine_vocal_path.clone();
        let instrumental = self.combine_instrumental_path.clone();
        let bgv = self.combine_bgv_path.clone();
        let output = self.combine_output_path.clone();
        let vocal_vol = self.combine_vocal_vol;
        let instrumental_vol = self.combine_instrumental_vol;
        let bgv_vol = self.combine_bgv_vol;

        let status = Arc::clone(&self.status);
        let is_processing = Arc::clone(&self.is_processing);
        let progress_stage = Arc::clone(&self.progress_stage);
        let progress_percent = Arc::clone(&self.progress_percent);
        let process_start_time = Arc::clone(&self.process_start_time);
        let combined_file = Arc::clone(&self.combined_file);
        let ctx = ctx.clone();

        *is_processing.lock().unwrap() = true;
        *process_start_time.lock().unwrap() = Some(Instant::now());
        *status.lock().unwrap() = "Combining stems...".to_string();
        *progress_stage.lock().unwrap() = "Mixing audio...".to_string();
        *progress_percent.lock().unwrap() = 50.0;
        *combined_file.lock().unwrap() = None;

        std::thread::spawn(move || {
            // Build ffmpeg command for mixing
            // Uses amix filter with volume adjustments
            let has_bgv = !bgv.is_empty() && std::path::Path::new(&bgv).exists();

            let filter = if has_bgv {
                format!(
                    "[0:a]volume={}[v];[1:a]volume={}[i];[2:a]volume={}[b];[v][i][b]amix=inputs=3:duration=longest:normalize=0[out]",
                    vocal_vol, instrumental_vol, bgv_vol
                )
            } else {
                format!(
                    "[0:a]volume={}[v];[1:a]volume={}[i];[v][i]amix=inputs=2:duration=longest:normalize=0[out]",
                    vocal_vol, instrumental_vol
                )
            };

            let mut cmd = tool_command(Tool::Ffmpeg);
            cmd.arg("-y") // Overwrite output
               .arg("-i").arg(&vocal)
               .arg("-i").arg(&instrumental);

            if has_bgv {
                cmd.arg("-i").arg(&bgv);
            }

            cmd.arg("-filter_complex").arg(&filter)
               .arg("-map").arg("[out]")
               .arg("-ac").arg("2") // Stereo output
               .arg("-ar").arg("44100") // Standard sample rate
               .arg(&output);

            let result = cmd.stdout(Stdio::piped())
                           .stderr(Stdio::piped())
                           .output();

            match result {
                Ok(output_result) => {
                    if output_result.status.success() {
                        *status.lock().unwrap() = "✅ Combine complete!".to_string();

                        // Load waveform and store output file
                        *progress_stage.lock().unwrap() = "Loading waveform...".to_string();
                        *progress_percent.lock().unwrap() = 90.0;
                        ctx.request_repaint();

                        let output_path = PathBuf::from(&output);
                        let (waveform, duration) = load_waveform(&output_path);
                        *combined_file.lock().unwrap() = Some(OutputFile {
                            label: "Full Mix".to_string(),
                            path: output_path,
                            waveform,
                            duration,
                        });
                    } else {
                        let stderr = String::from_utf8_lossy(&output_result.stderr);
                        *status.lock().unwrap() = format!("❌ {}", stderr.chars().take(300).collect::<String>());
                    }
                }
                Err(e) => {
                    *status.lock().unwrap() = format!("❌ ffmpeg failed: {}", e);
                }
            }

            *progress_stage.lock().unwrap() = String::new();
            *progress_percent.lock().unwrap() = 0.0;
            *is_processing.lock().unwrap() = false;
            ctx.request_repaint();
        });
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// SETTINGS TAB - voice model, engine, and external tool locations
// ═══════════════════════════════════════════════════════════════════════════

/// A path the user can override in Settings.
#[derive(Clone, Copy, PartialEq)]
enum PathSetting {
    Ffmpeg,
    AudioSeparator,
    RvcFast,
    RvcCliDir,
    Rmvpe,
    ContentVec,
    SeparatorModels,
    OutputDir,
    VoiceIndex,
}

impl PathSetting {
    fn label(self) -> &'static str {
        match self {
            PathSetting::Ffmpeg => "ffmpeg",
            PathSetting::AudioSeparator => "audio-separator",
            PathSetting::RvcFast => "rvc-fast engine",
            PathSetting::RvcCliDir => "rvc-cli folder",
            PathSetting::Rmvpe => "RMVPE pitch model",
            PathSetting::ContentVec => "ContentVec model",
            PathSetting::SeparatorModels => "Separation models",
            PathSetting::OutputDir => "Output folder",
            PathSetting::VoiceIndex => "Voice index",
        }
    }

    fn is_dir(self) -> bool {
        matches!(self, PathSetting::RvcCliDir | PathSetting::SeparatorModels | PathSetting::OutputDir)
    }

    fn file_filter(self) -> Option<(&'static str, &'static [&'static str])> {
        match self {
            PathSetting::Rmvpe | PathSetting::ContentVec => Some(("ONNX model", &["onnx"])),
            PathSetting::VoiceIndex => Some(("Index", &["index"])),
            _ => None,
        }
    }

    /// How to fix it when it cannot be found.
    fn fix_hint(self) -> &'static str {
        match self {
            PathSetting::Ffmpeg => "Install with `brew install ffmpeg`, or run scripts/setup.sh.",
            PathSetting::AudioSeparator => "Run scripts/setup.sh, or point this at an `audio-separator` executable.",
            PathSetting::RvcFast => "Run scripts/setup.sh, or point this at an `rvc-fast` executable.",
            PathSetting::RvcCliDir => "Optional (non-commercial license). Run scripts/setup.sh --with-rvc-cli.",
            PathSetting::Rmvpe | PathSetting::ContentVec => "Run scripts/setup.sh (it runs `rvc-fast download all`).",
            PathSetting::SeparatorModels => "Downloaded automatically the first time you separate.",
            PathSetting::OutputDir => "Created automatically.",
            PathSetting::VoiceIndex => "Optional. Improves likeness; picked up automatically from the model folder.",
        }
    }

    fn slot<'a>(self, s: &'a mut config::Settings) -> &'a mut Option<PathBuf> {
        match self {
            PathSetting::Ffmpeg => &mut s.ffmpeg,
            PathSetting::AudioSeparator => &mut s.audio_separator,
            PathSetting::RvcFast => &mut s.rvc_fast,
            PathSetting::RvcCliDir => &mut s.rvc_cli_dir,
            PathSetting::Rmvpe => &mut s.rmvpe_model,
            PathSetting::ContentVec => &mut s.contentvec_model,
            PathSetting::SeparatorModels => &mut s.separator_models_dir,
            PathSetting::OutputDir => &mut s.output_dir,
            PathSetting::VoiceIndex => &mut s.voice_index,
        }
    }
}

enum SettingsAction {
    Choose(PathSetting),
    Reset(PathSetting),
    ChooseVoiceModel,
    ClearVoiceModel,
    SetEngine(config::Engine),
    Recheck,
    OpenFolder(PathBuf),
    DismissNotices,
}

impl RvcApp {
    /// Explains why an action button is disabled, with a shortcut to Settings.
    fn draw_blocker_note(&mut self, ui: &mut egui::Ui, reason: &str) {
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(reason)
                .font(FontId::new(11.0, FontFamily::Proportional))
                .color(theme::ERROR));
            if ui.link(RichText::new("Open Settings").font(FontId::new(11.0, FontFamily::Proportional))).clicked() {
                self.tab = Tab::Settings;
            }
        });
    }

    /// Current value shown for a setting: (path, where it came from, configured-but-missing).
    fn path_setting_state(&self, which: PathSetting) -> (Option<PathBuf>, String, Option<PathBuf>) {
        let lookup = |l: &config::Lookup| {
            (
                l.found.as_ref().map(|r| r.path.clone()),
                l.found.as_ref().map(|r| r.source.label().to_string()).unwrap_or_default(),
                l.configured_missing.clone(),
            )
        };
        let fixed = |p: &PathBuf, configured: bool| {
            (Some(p.clone()), if configured { "set in Settings".to_string() } else { "default".to_string() }, None)
        };
        match which {
            PathSetting::Ffmpeg => lookup(&self.env.ffmpeg),
            PathSetting::AudioSeparator => lookup(&self.env.audio_separator),
            PathSetting::RvcFast => lookup(&self.env.rvc_fast),
            PathSetting::RvcCliDir => lookup(&self.env.rvc_cli),
            PathSetting::Rmvpe => lookup(&self.env.rmvpe),
            PathSetting::ContentVec => lookup(&self.env.contentvec),
            PathSetting::SeparatorModels => fixed(&self.env.separator_models_dir, self.settings.separator_models_dir.is_some()),
            PathSetting::OutputDir => fixed(&self.env.output_dir, self.settings.output_dir.is_some()),
            PathSetting::VoiceIndex => match &self.settings.voice_index {
                Some(p) if p.is_file() => (Some(p.clone()), "with voice model".to_string(), None),
                Some(p) => (None, String::new(), Some(p.clone())),
                None => (None, String::new(), None),
            },
        }
    }

    fn draw_path_row(&self, ui: &mut egui::Ui, which: PathSetting, required: bool, action: &mut Option<SettingsAction>) {
        let (path, source, configured_missing) = self.path_setting_state(which);
        let configured = self.settings.clone();
        let has_override = {
            let mut s = configured;
            which.slot(&mut s).is_some()
        };

        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
            let dot = match (&path, required) {
                (Some(_), _) => theme::SUCCESS,
                (None, true) => theme::ERROR,
                (None, false) => theme::TEXT_MUTED,
            };
            ui.painter().circle_filled(dot_rect.center(), 4.0, dot);
            ui.allocate_ui_with_layout(Vec2::new(150.0, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_min_width(150.0);
                ui.label(RichText::new(which.label()).font(FontId::new(12.0, FontFamily::Proportional)).color(theme::TEXT_PRIMARY));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if has_override && ui.small_button("Auto").on_hover_text("Forget the saved path and auto-detect").clicked() {
                    *action = Some(SettingsAction::Reset(which));
                }
                if ui.small_button("Choose…").clicked() {
                    *action = Some(SettingsAction::Choose(which));
                }
                let text = match &path {
                    Some(p) => RichText::new(p.display().to_string()).font(FontId::new(11.0, FontFamily::Monospace)).color(theme::TEXT_SECONDARY),
                    None if required => RichText::new("Not found").font(FontId::new(11.0, FontFamily::Proportional)).color(theme::ERROR),
                    None => RichText::new("Not set").font(FontId::new(11.0, FontFamily::Proportional)).color(theme::TEXT_MUTED),
                };
                ui.add(egui::Label::new(text).truncate());
            });
        });
        let mut note = match (&path, &configured_missing) {
            (_, Some(missing)) => format!("Saved path no longer exists: {}. {}", missing.display(), which.fix_hint()),
            (Some(_), None) => source,
            (None, None) => which.fix_hint().to_string(),
        };
        if which == PathSetting::AudioSeparator {
            for (p, why) in &self.env.audio_separator.rejected {
                note.push_str(&format!("  ·  Skipped {}: {}.", p.display(), why));
            }
        }
        ui.horizontal(|ui| {
            ui.add_space(166.0);
            ui.label(RichText::new(note).font(FontId::new(10.0, FontFamily::Proportional)).color(theme::TEXT_MUTED));
        });
        ui.add_space(6.0);
    }

    fn draw_settings_tab(&mut self, ui: &mut egui::Ui) {
        let mut action: Option<SettingsAction> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);

                if !self.startup_notices.is_empty() {
                    self.card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for note in &self.startup_notices {
                            ui.label(RichText::new(note).font(FontId::new(11.0, FontFamily::Proportional)).color(theme::TEXT_SECONDARY));
                        }
                        if ui.small_button("Dismiss").clicked() {
                            action = Some(SettingsAction::DismissNotices);
                        }
                    });
                    ui.add_space(16.0);
                }

                // ── Voice model ──────────────────────────────────────────
                self.card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.section_header(ui, "VOICE MODEL");
                    let vm = self.settings.voice_model();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(self.voice_model_button_label())
                            .font(FontId::new(14.0, FontFamily::Proportional))
                            .color(theme::TEXT_PRIMARY));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !vm.is_empty() && ui.small_button("Clear").clicked() {
                                action = Some(SettingsAction::ClearVoiceModel);
                            }
                            if ui.button("Choose voice model…").clicked() {
                                action = Some(SettingsAction::ChooseVoiceModel);
                            }
                        });
                    });
                    ui.add_space(6.0);
                    let show = |label: &str, p: &Option<PathBuf>, ui: &mut egui::Ui| {
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(Vec2::new(60.0, 16.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.set_min_width(60.0);
                                ui.label(RichText::new(label).font(FontId::new(10.0, FontFamily::Proportional)).color(theme::TEXT_MUTED));
                            });
                            let text = p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".to_string());
                            ui.add(egui::Label::new(RichText::new(text).font(FontId::new(11.0, FontFamily::Monospace)).color(theme::TEXT_SECONDARY)).truncate());
                        });
                    };
                    show(".onnx", &vm.onnx, ui);
                    show(".pth", &vm.pth, ui);
                    ui.add_space(6.0);
                    self.draw_path_row(ui, PathSetting::VoiceIndex, false, &mut action);
                    ui.label(RichText::new(
                        "rvc-fast uses the .onnx file; rvc-cli uses the .pth. Choosing either picks up the other \
                         (and a matching .index) from the same folder. To make an .onnx from a .pth, run \
                         `rvc-fast convert-model your-voice.pth`.")
                        .font(FontId::new(10.0, FontFamily::Proportional))
                        .color(theme::TEXT_MUTED));
                    match self.env.conversion_blocker(&self.settings) {
                        Some(reason) => {
                            ui.add_space(6.0);
                            ui.label(RichText::new(reason).font(FontId::new(11.0, FontFamily::Proportional)).color(theme::ERROR));
                        }
                        None => {
                            ui.add_space(6.0);
                            ui.label(RichText::new("Ready to convert.").font(FontId::new(11.0, FontFamily::Proportional)).color(theme::SUCCESS));
                        }
                    }
                });
                ui.add_space(16.0);

                // ── Engine ───────────────────────────────────────────────
                self.card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.section_header(ui, "CONVERSION ENGINE");
                    ui.horizontal(|ui| {
                        for engine in [config::Engine::RvcFast, config::Engine::RvcCli] {
                            if pill_button(ui, engine.label(), self.settings.engine == engine) && self.settings.engine != engine {
                                action = Some(SettingsAction::SetEngine(engine));
                            }
                            ui.add_space(8.0);
                        }
                    });
                    ui.add_space(4.0);
                    let blurb = match self.settings.engine {
                        config::Engine::RvcFast => "Bundled, MIT licensed. ONNX Runtime with CoreML on Apple Silicon. Needs an .onnx voice model.",
                        config::Engine::RvcCli => "Optional PyTorch engine (blaisewf/rvc-cli). Licensed CC BY-NC 4.0: non-commercial use only. Needs a .pth voice model.",
                    };
                    ui.label(RichText::new(blurb).font(FontId::new(10.0, FontFamily::Proportional)).color(theme::TEXT_MUTED));
                    ui.add_space(8.0);
                    let fast = self.settings.engine == config::Engine::RvcFast;
                    self.draw_path_row(ui, PathSetting::RvcFast, fast, &mut action);
                    self.draw_path_row(ui, PathSetting::Rmvpe, fast, &mut action);
                    self.draw_path_row(ui, PathSetting::ContentVec, fast, &mut action);
                    self.draw_path_row(ui, PathSetting::RvcCliDir, !fast, &mut action);
                });
                ui.add_space(16.0);

                // ── Tools ────────────────────────────────────────────────
                self.card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.section_header(ui, "TOOLS & FOLDERS");
                    self.draw_path_row(ui, PathSetting::Ffmpeg, true, &mut action);
                    self.draw_path_row(ui, PathSetting::AudioSeparator, true, &mut action);
                    self.draw_path_row(ui, PathSetting::SeparatorModels, false, &mut action);
                    self.draw_path_row(ui, PathSetting::OutputDir, false, &mut action);
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Re-check").on_hover_text("Look for tools again (e.g. after running setup.sh)").clicked() {
                            action = Some(SettingsAction::Recheck);
                        }
                        if ui.button("Open data folder").clicked() {
                            action = Some(SettingsAction::OpenFolder(self.paths.data_dir.clone()));
                        }
                    });
                    ui.add_space(4.0);
                    ui.label(RichText::new(format!(
                        "Settings: {}\nManaged install (scripts/setup.sh): {}",
                        self.paths.settings_file.display(),
                        self.paths.runtime_dir.display()
                    )).font(FontId::new(10.0, FontFamily::Monospace)).color(theme::TEXT_MUTED));
                });
                ui.add_space(16.0);

                ui.label(RichText::new(
                    "Responsible use: only convert voices you own or have explicit permission to use, \
                     and respect the licenses of the models you download.")
                    .font(FontId::new(10.0, FontFamily::Proportional))
                    .color(theme::TEXT_MUTED));
                ui.add_space(24.0);
            });

        // Run actions outside the closures: rfd dialogs panic inside nested egui callbacks.
        match action {
            None => {}
            Some(SettingsAction::Choose(which)) => {
                let current = self.path_setting_state(which).0;
                let mut dialog = rfd::FileDialog::new();
                if let Some(dir) = current.as_ref().and_then(|p| if which.is_dir() { Some(p.as_path()) } else { p.parent() }) {
                    dialog = dialog.set_directory(dir);
                }
                if let Some((name, exts)) = which.file_filter() {
                    dialog = dialog.add_filter(name, exts);
                }
                let picked = if which.is_dir() { dialog.pick_folder() } else { dialog.pick_file() };
                if let Some(p) = picked {
                    *which.slot(&mut self.settings) = Some(p);
                    self.save_settings();
                }
            }
            Some(SettingsAction::Reset(which)) => {
                *which.slot(&mut self.settings) = None;
                self.save_settings();
            }
            Some(SettingsAction::ChooseVoiceModel) => self.choose_voice_model(),
            Some(SettingsAction::ClearVoiceModel) => {
                self.settings.clear_voice_model();
                self.save_settings();
            }
            Some(SettingsAction::SetEngine(engine)) => {
                self.settings.engine = engine;
                self.save_settings();
            }
            Some(SettingsAction::Recheck) => {
                self.refresh_env();
                eprintln!("[vokl] re-checked dependencies:\n{}", self.env.summary(&self.settings));
            }
            Some(SettingsAction::OpenFolder(dir)) => {
                let _ = std::fs::create_dir_all(&dir);
                let _ = Command::new("open").arg(&dir).spawn();
            }
            Some(SettingsAction::DismissNotices) => self.startup_notices.clear(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(engine: EngineCommand, index: Option<PathBuf>) -> ConversionJob {
        ConversionJob {
            engine,
            index,
            pitch: -2,
            f0_method: "rmvpe".into(),
            index_rate: 0.4,
            volume_envelope: 0.25,
            protect: 0.5,
            clean_audio: true,
            clean_strength: 0.5,
            child_path: "/opt/homebrew/bin:/usr/bin".into(),
        }
    }

    fn args(cmd: &Command) -> Vec<String> {
        cmd.get_args().map(|a| a.to_string_lossy().to_string()).collect()
    }

    #[test]
    fn rvc_fast_command_line() {
        let fast = EngineCommand::Fast {
            exe: "/rt/venv/bin/rvc-fast".into(),
            model: "/m/voice.onnx".into(),
            rmvpe: "/rt/models/rmvpe.onnx".into(),
            contentvec: "/rt/models/vec-768-layer-12.onnx".into(),
        };
        let cmd = job(fast.clone(), Some("/m/voice.index".into())).command("in.wav", "out.wav");
        assert_eq!(cmd.get_program(), "/rt/venv/bin/rvc-fast");
        assert_eq!(
            args(&cmd),
            ["convert", "in.wav", "-o", "out.wav", "-m", "/m/voice.onnx", "--f0-model", "/rt/models/rmvpe.onnx",
             "--hubert", "/rt/models/vec-768-layer-12.onnx", "-p", "-2", "--index-rate", "0.40", "--protect", "0.500",
             "-i", "/m/voice.index"]
        );
        // No index: the flag is omitted rather than passed empty.
        let cmd = job(fast, None).command("in.wav", "out.wav");
        assert!(!args(&cmd).contains(&"-i".to_string()));
        assert!(cmd.get_envs().any(|(k, v)| k == "PATH" && v == Some("/opt/homebrew/bin:/usr/bin".as_ref())));
    }

    #[test]
    fn rvc_cli_command_line() {
        let cli = EngineCommand::Cli { dir: "/rt/rvc-cli".into(), pth: "/m/voice.pth".into() };
        let cmd = job(cli, None).command("in.wav", "out.wav");
        assert_eq!(cmd.get_program(), "/rt/rvc-cli/venv/bin/python");
        assert_eq!(cmd.get_current_dir(), Some(std::path::Path::new("/rt/rvc-cli")));
        let a = args(&cmd);
        assert_eq!(a[0], "/rt/rvc-cli/rvc_cli.py");
        assert_eq!(a[1], "infer");
        let pos = |flag: &str| a.iter().position(|x| x == flag).unwrap();
        assert_eq!(a[pos("--pth_path") + 1], "/m/voice.pth");
        assert_eq!(a[pos("--index_path") + 1], "");
        assert_eq!(a[pos("--clean_strength") + 1], "0.5");
    }

    #[test]
    fn run_dirs_are_fresh_and_only_vokl_folders_are_cleaned() {
        let base = std::env::temp_dir().join(format!("vokl-rundir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let a = new_run_dir(&base, "cover").unwrap();
        let b = new_run_dir(&base, "cover").unwrap();
        assert_ne!(a, b, "two runs of the same song must not share a folder");
        assert!(is_run_dir(&a) && is_run_dir(&b));
        // A tool writing the same deterministic name in both runs is still "new" in each.
        std::fs::write(a.join("song_(Vocals)_model.wav"), b"x").unwrap();
        assert_eq!(std::fs::read_dir(&b).unwrap().count(), 0);

        // Things VOKL did not create must survive cleanup.
        let foreign_dir = base.join("my-stuff");
        std::fs::create_dir_all(&foreign_dir).unwrap();
        std::fs::write(foreign_dir.join("keep.wav"), b"x").unwrap();
        std::fs::write(base.join("loose.wav"), b"x").unwrap();
        let export_tmp = base.join(unique_name(EXPORT_TEMP_PREFIX, Some("wav")));
        std::fs::write(&export_tmp, b"x").unwrap();
        #[cfg(unix)]
        {
            // A symlink named like a run folder is never followed.
            let link = base.join(format!("{}evil", RUN_DIR_PREFIX));
            std::os::unix::fs::symlink(&foreign_dir, &link).unwrap();
            assert!(!is_run_dir(&link));
        }

        clean_work_dir(&base);
        assert!(!a.exists() && !b.exists() && !export_tmp.exists());
        assert!(foreign_dir.join("keep.wav").is_file());
        assert!(base.join("loose.wav").is_file());

        // remove_run_dir refuses non-run folders.
        remove_run_dir(&foreign_dir);
        assert!(foreign_dir.is_dir());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn mute_and_solo_levels() {
        assert_eq!(effective_level(0.8, false, false, false), 0.8);
        assert_eq!(effective_level(0.8, true, false, false), 0.0);
        assert_eq!(effective_level(0.8, false, false, true), 0.0);
        assert_eq!(effective_level(0.8, false, true, true), 0.8);
        assert_eq!(effective_level(0.8, true, true, true), 0.0);
    }

    /// All effects bypassed (each processor's own bypass condition).
    fn fx_off() -> EffectParams {
        let p = EffectParams::new();
        p.gate_threshold.store(-60.0);
        p.input_gain.store(0.0);
        p.comp_ratio.store(1.0);
        p.eq_low_gain.store(0.0);
        p.eq_mid_gain.store(0.0);
        p.eq_high_gain.store(0.0);
        p.reverb_wet.store(0.0);
        p.delay_wet.store(0.0);
        p
    }

    fn tone(n: usize, amp: f32) -> Vec<i16> {
        (0..n).map(|i| ((i as f32 * 0.05).sin() * amp) as i16).collect()
    }

    fn shared(v: Vec<i16>) -> Arc<Vec<i16>> {
        Arc::new(v)
    }

    fn tracks(n: usize) -> MixTracks {
        MixTracks {
            vocal: shared(tone(n, 8000.0)),
            inst: shared(tone(n, 4000.0)),
            bgv: shared(Vec::new()),
            original: shared(tone(n, 6000.0)),
        }
    }

    /// Only the instrumental, at unity gain, everything else silent.
    fn inst_only(signal: Vec<i16>) -> (MixTracks, MixLevels) {
        let t = MixTracks { inst: shared(signal), ..Default::default() };
        (t, MixLevels { vocal: 0.0, inst: 1.0, bgv: 0.0, original: 0.0 })
    }

    #[test]
    fn limiter_is_bit_exact_below_the_ceiling() {
        // Peaks just under -1 dBFS (and a full-scale-ish -1.2 dBFS sine) at unity gain.
        let peak = (LIMITER_CEILING - 1.0) as i16;
        let mut signal: Vec<i16> = (0..44100 * 2)
            .map(|i| ((i as f32 * 0.031).sin() * 0.87 * 32768.0) as i16)
            .collect();
        signal[1000] = peak;
        signal[1001] = -peak;
        let (t, levels) = inst_only(signal.clone());
        let out = render_mix(t, levels, fx_off());
        assert_eq!(out.len(), signal.len(), "limiter latency must be compensated");
        assert_eq!(out, signal, "material under the ceiling must pass unchanged");
    }

    #[test]
    fn limiter_holds_the_ceiling_and_recovers_exactly() {
        let n = 44100 * 2; // one second of stereo
        let mut signal: Vec<i16> = (0..n).map(|i| ((i as f32 * 0.02).sin() * 6000.0) as i16).collect();
        // A loud burst in the first 100 ms (well over the ceiling)
        for (i, s) in signal.iter_mut().enumerate().take(8820) {
            *s = if i % 2 == 0 { 32000 } else { -32000 };
        }
        let (t, levels) = inst_only(signal.clone());
        let out = render_mix(t, levels, fx_off());
        assert_eq!(out.len(), signal.len());
        let max = out.iter().map(|&x| (x as i32).abs()).max().unwrap();
        assert!(max as f32 <= LIMITER_CEILING + 1.0, "peak {} over ceiling", max);
        // Long after the burst (release finished) the quiet signal is untouched again.
        assert_eq!(&out[n - 4000..], &signal[n - 4000..]);
    }

    #[test]
    fn preview_source_and_export_render_are_identical() {
        let n = 44100;
        let params = Arc::new(EffectParams::new()); // default vocal chain
        let gain = |v: f32| Arc::new(AtomicF32::new(v));
        let gains = MixGains { vocal: gain(1.0), inst: gain(1.0), bgv: gain(1.0), original: gain(0.0) };
        let preview: Vec<i16> = DynamicMixer::new(tracks(n), gains, params, MIX_SAMPLE_RATE, 0).collect();
        let levels = MixLevels { vocal: 1.0, inst: 1.0, bgv: 1.0, original: 0.0 };
        assert_eq!(preview, render_mix(tracks(n), levels, EffectParams::new()));
    }

    #[test]
    fn export_render_applies_levels_mute_and_fx() {
        let n = 44100 * 2;
        let all = MixLevels { vocal: 1.0, inst: 1.0, bgv: 1.0, original: 0.0 };
        // Muting the vocal leaves exactly the instrumental (it is under the ceiling).
        let inst_only = render_mix(tracks(n), MixLevels { vocal: 0.0, ..all }, fx_off());
        assert_eq!(inst_only, tone(n, 4000.0));
        // The original vocal is mixed in when unmuted.
        let with_orig = render_mix(tracks(n), MixLevels { vocal: 0.0, original: 1.0, ..all }, fx_off());
        assert_ne!(with_orig, inst_only);
        // Vocal FX change the rendered file (they are not preview-only).
        let dry = render_mix(tracks(n), all, fx_off());
        let wet_params = fx_off();
        wet_params.reverb_wet.store(0.5);
        wet_params.reverb_size.store(0.8);
        let wet = render_mix(tracks(n), all, wet_params);
        assert_eq!(dry.len(), wet.len());
        assert_ne!(dry, wet);
        // Rendering is deterministic.
        assert_eq!(render_mix(tracks(n), all, fx_off()), dry);
    }

    #[test]
    fn eq_keeps_channels_independent() {
        // A signal only in the left channel must not leak into the right
        // channel through shared filter state (the old interleaved bug).
        let n = 44100 * 2;
        let left_only: Vec<i16> = (0..n).map(|i| if i % 2 == 0 { ((i as f32 * 0.03).sin() * 5000.0) as i16 } else { 0 }).collect();
        let t = MixTracks { vocal: shared(left_only), ..Default::default() };
        let params = fx_off();
        params.eq_mid_gain.store(6.0);
        params.eq_high_gain.store(4.0);
        let out = render_mix(t, MixLevels { vocal: 1.0, inst: 0.0, bgv: 0.0, original: 0.0 }, params);
        assert!(out.iter().skip(1).step_by(2).all(|&r| r == 0), "right channel must stay silent");
        assert!(out.iter().step_by(2).any(|&l| l != 0));
    }

    #[test]
    fn wav_writer_produces_a_valid_header() {
        let path = std::env::temp_dir().join(format!("vokl-wav-{}.wav", std::process::id()));
        let samples: Vec<i16> = vec![0, 1, -1, 32767, -32768, 5];
        write_wav_16(&path, &samples, 44100, 2).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize, bytes.len() - 8);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 44100);
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize, samples.len() * 2);
        assert_eq!(i16::from_le_bytes([bytes[44 + 6], bytes[44 + 7]]), 32767);
    }

    #[test]
    fn progress_percent_parsing() {
        assert_eq!(parse_progress_percent(" 42%|████      | 42/100"), Some(42.0));
        assert_eq!(parse_progress_percent("Processing: 7.5% done"), Some(7.5));
        assert_eq!(parse_progress_percent("no progress here"), None);
    }

    #[test]
    fn run_streaming_reports_the_error_line() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo loading; echo 'Error: model not found' >&2; exit 3"]);
        let mut seen = Vec::new();
        let err = run_streaming(cmd, "Test tool", |l| seen.push(l.to_string())).unwrap_err();
        assert!(err.contains("Error: model not found"), "{}", err);
        assert!(seen.contains(&"loading".to_string()));

        let mut ok = Command::new("/bin/sh");
        ok.args(["-c", "printf '10%%\\r50%%\\r100%%\\n'"]);
        let mut pcts = Vec::new();
        run_streaming(ok, "Test tool", |l| pcts.extend(parse_progress_percent(l))).unwrap();
        assert_eq!(pcts, vec![10.0, 50.0, 100.0]);

        let missing = Command::new("/nonexistent/tool");
        assert!(run_streaming(missing, "Missing tool", |_| {}).unwrap_err().contains("Could not start Missing tool"));
    }
}
