//! Settings persistence and discovery of the external tools VOKL drives.
//!
//! VOKL itself only does UI, playback and mixing. The heavy lifting happens in
//! external programs (ffmpeg, audio-separator, an RVC engine) plus a few model
//! files. Every one of them is resolved in the same order:
//!
//! 1. an explicit path saved in `settings.json`,
//! 2. the managed install created by `scripts/setup.sh` (`<data dir>/runtime`),
//! 3. `PATH`,
//! 4. common Homebrew / Python install locations (apps launched from Finder get
//!    a minimal `PATH`, so this step matters in practice).
//!
//! Nothing here touches the UI, which keeps it unit-testable.

use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

/// Folder name under `~/Library/Application Support`.
pub const APP_DIR_NAME: &str = "VOKL";
/// Environment variable that overrides the data directory (used by tests,
/// `VOKL_HOME=... scripts/setup.sh` installs, and portable setups).
pub const DATA_DIR_ENV: &str = "VOKL_HOME";
pub const SETTINGS_FILE: &str = "settings.json";

/// The fast ONNX engine ships with VOKL; rvc-cli is an optional extra.
pub const RMVPE_FILE: &str = "rmvpe.onnx";
/// Oldest audio-separator VOKL is tested with. Older releases (e.g. the 0.16
/// that some Homebrew-Python setups carry) have no Roformer models.
pub const MIN_AUDIO_SEPARATOR: &str = "0.41.0";
pub const CONTENTVEC_FILES: &[&str] = &["vec-768-layer-12.onnx", "vec-768-layer-12_fp16.onnx"];

// ═══════════════════════════════════════════════════════════════════════════
// SETTINGS
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Engine {
    /// Bundled `rvc-fast` (ONNX Runtime + CoreML). Needs an `.onnx` voice model.
    #[default]
    RvcFast,
    /// Optional third-party `rvc-cli` (PyTorch). Needs a `.pth` voice model.
    RvcCli,
}

impl Engine {
    pub fn label(&self) -> &'static str {
        match self {
            Engine::RvcFast => "rvc-fast (ONNX)",
            Engine::RvcCli => "rvc-cli (PyTorch)",
        }
    }
}

/// Everything the user can configure. Every path is optional: `None` means
/// "auto-detect". Unknown keys are ignored and missing keys take defaults, so
/// older and newer settings files both load.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default)]
pub struct Settings {
    pub engine: Engine,
    pub voice_model_onnx: Option<PathBuf>,
    pub voice_model_pth: Option<PathBuf>,
    pub voice_index: Option<PathBuf>,
    pub ffmpeg: Option<PathBuf>,
    pub audio_separator: Option<PathBuf>,
    pub rvc_fast: Option<PathBuf>,
    pub rvc_cli_dir: Option<PathBuf>,
    pub rmvpe_model: Option<PathBuf>,
    pub contentvec_model: Option<PathBuf>,
    pub separator_models_dir: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
}

impl Settings {
    /// Load settings. A missing file yields defaults. A corrupt file is moved
    /// aside to `settings.json.bad` (so the user's data is not lost) and
    /// defaults are returned together with a warning.
    pub fn load(path: &Path) -> (Settings, Option<String>) {
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Settings::default(), None),
            Err(e) => {
                return (
                    Settings::default(),
                    Some(format!("Could not read {}: {}", path.display(), e)),
                )
            }
        };
        match serde_json::from_str::<Settings>(&text) {
            Ok(s) => (s, None),
            Err(e) => {
                let backup = path.with_extension("json.bad");
                let _ = fs::rename(path, &backup);
                (
                    Settings::default(),
                    Some(format!(
                        "Settings file was unreadable ({}); saved a copy to {} and started fresh.",
                        e,
                        backup.display()
                    )),
                )
            }
        }
    }

    /// Write atomically (temp file + rename) so a crash never leaves a
    /// half-written settings file behind.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Could not create {}: {}", parent.display(), e))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json).map_err(|e| format!("Could not write {}: {}", tmp.display(), e))?;
        fs::rename(&tmp, path).map_err(|e| format!("Could not save {}: {}", path.display(), e))
    }

    /// Record a user-chosen voice model (`.pth` or `.onnx`). Companion files
    /// with the same name in the same folder (the other format, and a matching
    /// `.index`) are picked up automatically.
    pub fn set_voice_model(&mut self, chosen: &Path) {
        let vm = VoiceModel::from_choice(chosen);
        self.voice_model_onnx = vm.onnx;
        self.voice_model_pth = vm.pth;
        self.voice_index = vm.index;
    }

    pub fn clear_voice_model(&mut self) {
        self.voice_model_onnx = None;
        self.voice_model_pth = None;
        self.voice_index = None;
    }

    pub fn voice_model(&self) -> VoiceModel {
        VoiceModel {
            onnx: self.voice_model_onnx.clone(),
            pth: self.voice_model_pth.clone(),
            index: self.voice_index.clone(),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// VOICE MODEL
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VoiceModel {
    pub onnx: Option<PathBuf>,
    pub pth: Option<PathBuf>,
    pub index: Option<PathBuf>,
}

impl VoiceModel {
    pub fn from_choice(chosen: &Path) -> VoiceModel {
        let ext = chosen
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let sibling = |ext: &str| {
            let p = chosen.with_extension(ext);
            p.is_file().then_some(p)
        };
        let (onnx, pth) = match ext.as_str() {
            "onnx" => (Some(chosen.to_path_buf()), sibling("pth")),
            _ => (sibling("onnx"), Some(chosen.to_path_buf())),
        };
        VoiceModel { onnx, pth, index: find_index_for(chosen) }
    }

    pub fn is_empty(&self) -> bool {
        self.onnx.is_none() && self.pth.is_none()
    }

    /// Short human name for the UI: the file stem of whichever model is set.
    pub fn display_name(&self) -> Option<String> {
        self.onnx
            .as_ref()
            .or(self.pth.as_ref())
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().to_string())
    }
}

/// RVC training writes indexes named like `added_IVF1024_Flat_nprobe_1_<name>_v2.index`
/// next to the `.pth`. Prefer an index whose name contains the model's stem;
/// fall back to the only index in the folder, if there is exactly one.
pub fn find_index_for(model: &Path) -> Option<PathBuf> {
    let dir = model.parent()?;
    let stem = model.file_stem()?.to_string_lossy().to_lowercase();
    let mut indexes: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e.eq_ignore_ascii_case("index")).unwrap_or(false))
        .collect();
    indexes.sort();
    if let Some(m) = indexes.iter().find(|p| {
        p.file_name().map(|n| n.to_string_lossy().to_lowercase().contains(&stem)).unwrap_or(false)
    }) {
        return Some(m.clone());
    }
    if indexes.len() == 1 {
        return indexes.pop();
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// DIRECTORIES + LEGACY MIGRATION
// ═══════════════════════════════════════════════════════════════════════════

/// All locations derived from the data directory.
#[derive(Clone, Debug)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub settings_file: PathBuf,
    pub temp_dir: PathBuf,
    /// Created by `scripts/setup.sh`.
    pub runtime_dir: PathBuf,
    pub managed_bin: PathBuf,
    pub managed_models: PathBuf,
    pub managed_rvc_cli: PathBuf,
    /// Default cache for audio-separator weights (its own default is /tmp,
    /// which macOS clears, forcing re-downloads).
    pub separator_models: PathBuf,
}

impl AppPaths {
    pub fn new(data_dir: PathBuf) -> AppPaths {
        let runtime_dir = data_dir.join("runtime");
        AppPaths {
            settings_file: data_dir.join(SETTINGS_FILE),
            // App-specific name: VOKL only ever deletes its own run folders in here.
            temp_dir: data_dir.join("vokl-work"),
            managed_bin: runtime_dir.join("venv").join("bin"),
            managed_models: runtime_dir.join("models"),
            managed_rvc_cli: runtime_dir.join("rvc-cli"),
            separator_models: data_dir.join("separator-models"),
            runtime_dir,
            data_dir,
        }
    }
}

/// `$VOKL_HOME` if set (and non-empty), otherwise the platform data dir.
/// Returns `(dir, is_default)`; legacy migration only runs for the default.
pub fn resolve_data_dir(env_override: Option<OsString>, home: &Path) -> (PathBuf, bool) {
    if let Some(v) = env_override.filter(|v| !v.is_empty()) {
        return (PathBuf::from(v), false);
    }
    (default_data_dir(home), true)
}

pub fn default_data_dir(home: &Path) -> PathBuf {
    if cfg!(target_os = "macos") {
        home.join("Library").join("Application Support").join(APP_DIR_NAME)
    } else {
        home.join(".local").join("share").join("vokl")
    }
}

/// Data directories used by earlier builds (the app was called "RVC Studio").
pub fn legacy_data_dirs(home: &Path) -> Vec<PathBuf> {
    vec![
        home.join("Library").join("Application Support").join("RVC Studio"),
        home.join(".rvc-studio"),
    ]
}

/// Old builds kept only loose work files (no folders) in `temp`. Delete those
/// files and the folder if it is then empty; never recurse into anything else.
fn discard_legacy_temp(temp: &Path) {
    let is_real_dir = fs::symlink_metadata(temp).map(|m| m.is_dir()).unwrap_or(false);
    if !is_real_dir {
        return;
    }
    if let Ok(entries) = fs::read_dir(temp) {
        for entry in entries.flatten() {
            if fs::symlink_metadata(entry.path()).map(|m| m.is_file()).unwrap_or(false) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    let _ = fs::remove_dir(temp);
}

#[derive(Debug, PartialEq)]
pub enum MigrationOutcome {
    /// The whole legacy folder was renamed to the new location.
    Moved { from: PathBuf },
    /// The new folder already existed; `moved` entries were carried over.
    Merged { from: PathBuf, moved: usize },
    Failed { from: PathBuf, error: String },
}

/// Move data from legacy folders into `new_dir`. Never overwrites anything in
/// `new_dir`; the transient `temp` folder is discarded rather than migrated.
pub fn migrate_legacy_data(legacy_dirs: &[PathBuf], new_dir: &Path) -> Vec<MigrationOutcome> {
    let mut out = Vec::new();
    for legacy in legacy_dirs {
        let is_real_dir = fs::symlink_metadata(legacy).map(|m| m.is_dir()).unwrap_or(false);
        if !is_real_dir || legacy == new_dir {
            continue;
        }
        discard_legacy_temp(&legacy.join("temp"));
        if !new_dir.exists() {
            if let Some(parent) = new_dir.parent() {
                let _ = fs::create_dir_all(parent);
            }
            match fs::rename(legacy, new_dir) {
                Ok(()) => out.push(MigrationOutcome::Moved { from: legacy.clone() }),
                Err(e) => out.push(MigrationOutcome::Failed { from: legacy.clone(), error: e.to_string() }),
            }
            continue;
        }
        let mut moved = 0;
        let mut error = None;
        if let Ok(entries) = fs::read_dir(legacy) {
            for entry in entries.flatten() {
                let dest = new_dir.join(entry.file_name());
                if dest.exists() {
                    continue;
                }
                match fs::rename(entry.path(), &dest) {
                    Ok(()) => moved += 1,
                    Err(e) => error = Some(e.to_string()),
                }
            }
        }
        // Only succeeds once the legacy folder is empty; otherwise it stays put.
        let _ = fs::remove_dir(legacy);
        match error {
            Some(error) => out.push(MigrationOutcome::Failed { from: legacy.clone(), error }),
            None => out.push(MigrationOutcome::Merged { from: legacy.clone(), moved }),
        }
    }
    out
}

/// Earlier builds wrote to `~/Music/Separated`; keep using it if it exists.
pub fn default_output_dir(home: &Path) -> PathBuf {
    let legacy = home.join("Music").join("Separated");
    if legacy.is_dir() {
        legacy
    } else {
        home.join("Music").join(APP_DIR_NAME)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// TOOL DISCOVERY
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Settings,
    Managed,
    Path,
    CommonLocation,
    /// Found next to the selected voice model.
    VoiceModelFolder,
}

impl Source {
    pub fn label(&self) -> &'static str {
        match self {
            Source::Settings => "set in Settings",
            Source::Managed => "installed by setup.sh",
            Source::Path => "found on PATH",
            Source::CommonLocation => "auto-detected",
            Source::VoiceModelFolder => "next to voice model",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub path: PathBuf,
    pub source: Source,
}

/// Result of looking for one dependency. `configured_missing` is set when the
/// user saved a path that no longer exists (we then fell back to discovery).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Lookup {
    pub found: Option<Resolved>,
    pub configured_missing: Option<PathBuf>,
    /// Auto-detected copies that were skipped, with the reason (e.g. too old).
    pub rejected: Vec<(PathBuf, String)>,
}

impl Lookup {
    pub fn path(&self) -> Option<&Path> {
        self.found.as_ref().map(|r| r.path.as_path())
    }
}

/// Where to look besides settings: kept as data so tests can fake it.
#[derive(Clone, Debug, Default)]
pub struct SearchDirs {
    pub managed_bin: PathBuf,
    pub path_dirs: Vec<PathBuf>,
    pub common_dirs: Vec<PathBuf>,
}

impl SearchDirs {
    pub fn from_system(paths: &AppPaths, path_var: Option<OsString>, home: &Path) -> SearchDirs {
        SearchDirs {
            managed_bin: paths.managed_bin.clone(),
            path_dirs: path_var.map(|p| std::env::split_paths(&p).collect()).unwrap_or_default(),
            common_dirs: common_bin_dirs(home),
        }
    }
}

/// Homebrew, python.org framework builds (newest first), and pip `--user` dirs.
pub fn common_bin_dirs(home: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![PathBuf::from("/opt/homebrew/bin"), PathBuf::from("/usr/local/bin")];
    dirs.extend(versioned_subdirs(Path::new("/Library/Frameworks/Python.framework/Versions"), "bin"));
    dirs.extend(versioned_subdirs(&home.join("Library").join("Python"), "bin"));
    dirs.push(home.join(".local").join("bin"));
    dirs.push(PathBuf::from("/usr/bin"));
    dirs
}

/// `<root>/<version>/<leaf>` for every version folder, highest version first.
fn versioned_subdirs(root: &Path, leaf: &str) -> Vec<PathBuf> {
    let mut versions: Vec<(Vec<u32>, PathBuf)> = fs::read_dir(root)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    let key: Vec<u32> = name.split('.').map(|p| p.parse().ok()).collect::<Option<_>>()?;
                    Some((key, e.path().join(leaf)))
                })
                .collect()
        })
        .unwrap_or_default();
    versions.sort_by(|a, b| b.0.cmp(&a.0));
    versions.into_iter().map(|(_, p)| p).collect()
}

pub fn is_executable(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(m) if m.is_file() => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                m.permissions().mode() & 0o111 != 0
            }
            #[cfg(not(unix))]
            {
                true
            }
        }
        _ => false,
    }
}

/// Resolve an executable by name: settings, managed venv, PATH, common dirs.
pub fn find_executable(name: &str, configured: Option<&Path>, dirs: &SearchDirs) -> Lookup {
    find_executable_checked(name, configured, dirs, |_| Ok(()))
}

/// Like `find_executable`, but auto-detected candidates must pass `check`
/// (an explicitly configured path is always honored: it is the user's call).
pub fn find_executable_checked(
    name: &str,
    configured: Option<&Path>,
    dirs: &SearchDirs,
    check: impl Fn(&Path) -> Result<(), String>,
) -> Lookup {
    let mut lookup = Lookup::default();
    if let Some(p) = configured {
        if is_executable(p) {
            lookup.found = Some(Resolved { path: p.to_path_buf(), source: Source::Settings });
            return lookup;
        }
        lookup.configured_missing = Some(p.to_path_buf());
    }
    let tiers: [(&[PathBuf], Source); 3] = [
        (std::slice::from_ref(&dirs.managed_bin), Source::Managed),
        (&dirs.path_dirs, Source::Path),
        (&dirs.common_dirs, Source::CommonLocation),
    ];
    for (candidates, source) in tiers {
        for dir in candidates {
            let p = dir.join(name);
            if !is_executable(&p) || lookup.rejected.iter().any(|(r, _)| r == &p) {
                continue;
            }
            match check(&p) {
                Ok(()) => {
                    lookup.found = Some(Resolved { path: p, source });
                    return lookup;
                }
                Err(why) => lookup.rejected.push((p, why)),
            }
        }
    }
    lookup
}

/// Version of an installed Python distribution that provides `script`,
/// read from the `<dist>-<version>.dist-info` folder next to the script's
/// interpreter. Pure filesystem work (no subprocess), so it is cheap enough to
/// run on every re-check. `None` if it cannot be determined.
pub fn python_dist_version(script: &Path, dist: &str) -> Option<String> {
    let head = fs::read(script).ok()?;
    let first = head.split(|b| *b == b'\n').next()?;
    let first = std::str::from_utf8(first).ok()?;
    let interp = PathBuf::from(first.strip_prefix("#!")?.split_whitespace().next()?);
    if interp.file_name()?.to_string_lossy() == "env" {
        return None;
    }
    // Venvs keep their own lib/ next to bin/; other installs may be symlinks
    // (Homebrew), so also try the resolved interpreter location.
    let mut prefixes = vec![interp.parent()?.parent()?.to_path_buf()];
    if let Ok(real) = fs::canonicalize(&interp) {
        if let Some(p) = real.parent().and_then(|b| b.parent()) {
            prefixes.push(p.to_path_buf());
        }
    }
    let wanted = format!("{}-", dist.replace('-', "_").to_lowercase());
    for prefix in prefixes {
        let Ok(libs) = fs::read_dir(prefix.join("lib")) else { continue };
        for lib in libs.flatten() {
            let Ok(entries) = fs::read_dir(lib.path().join("site-packages")) else { continue };
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_lowercase();
                if let Some(rest) = name.strip_prefix(&wanted) {
                    if let Some(version) = rest.strip_suffix(".dist-info") {
                        return Some(version.to_string());
                    }
                }
            }
        }
    }
    None
}

/// `a >= b` for dotted numeric versions ("0.41.0" >= "0.16.4").
pub fn version_at_least(a: &str, b: &str) -> bool {
    let parse = |v: &str| -> Vec<u64> {
        v.split('.').map(|p| p.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0)).collect()
    };
    let (mut a, mut b) = (parse(a), parse(b));
    let n = a.len().max(b.len());
    a.resize(n, 0);
    b.resize(n, 0);
    a >= b
}

/// Accept audio-separator copies that are new enough (or of unknown version).
fn audio_separator_ok(p: &Path) -> Result<(), String> {
    match python_dist_version(p, "audio-separator") {
        Some(v) if !version_at_least(&v, MIN_AUDIO_SEPARATOR) => {
            Err(format!("version {} is too old (needs {}+ for Roformer models)", v, MIN_AUDIO_SEPARATOR))
        }
        _ => Ok(()),
    }
}

/// Resolve a data file (model weights, a folder): settings first, then each
/// candidate in order. `valid` decides whether a candidate is usable.
pub fn find_file(
    configured: Option<&Path>,
    candidates: &[(PathBuf, Source)],
    valid: impl Fn(&Path) -> bool,
) -> Lookup {
    let mut lookup = Lookup::default();
    if let Some(p) = configured {
        if valid(p) {
            lookup.found = Some(Resolved { path: p.to_path_buf(), source: Source::Settings });
            return lookup;
        }
        lookup.configured_missing = Some(p.to_path_buf());
    }
    for (p, source) in candidates {
        if valid(p) {
            lookup.found = Some(Resolved { path: p.clone(), source: *source });
            return lookup;
        }
    }
    lookup
}

/// An rvc-cli checkout is usable when it has its script and its own venv.
pub fn is_rvc_cli_dir(dir: &Path) -> bool {
    dir.join("rvc_cli.py").is_file() && dir.join("venv").join("bin").join("python").is_file()
}

/// Snapshot of every dependency, recomputed whenever settings change.
#[derive(Clone, Debug)]
pub struct Environment {
    pub ffmpeg: Lookup,
    pub ffprobe: Lookup,
    pub audio_separator: Lookup,
    pub rvc_fast: Lookup,
    pub rvc_cli: Lookup,
    pub rmvpe: Lookup,
    pub contentvec: Lookup,
    pub separator_models_dir: PathBuf,
    pub output_dir: PathBuf,
    /// `PATH` for child processes: tool dirs first, then the system defaults.
    pub child_path: OsString,
}

impl Environment {
    pub fn detect(settings: &Settings, paths: &AppPaths, dirs: &SearchDirs, home: &Path) -> Environment {
        let ffmpeg = find_executable("ffmpeg", settings.ffmpeg.as_deref(), dirs);
        // ffprobe ships with ffmpeg: prefer the sibling of whichever ffmpeg we use.
        let ffprobe_sibling = ffmpeg.path().and_then(|p| p.parent()).map(|d| d.join("ffprobe"));
        let ffprobe = match ffprobe_sibling.filter(|p| is_executable(p)) {
            Some(p) => Lookup {
                found: Some(Resolved { path: p, source: ffmpeg.found.as_ref().map(|r| r.source).unwrap_or(Source::Path) }),
                ..Default::default()
            },
            None => find_executable("ffprobe", None, dirs),
        };
        let audio_separator =
            find_executable_checked("audio-separator", settings.audio_separator.as_deref(), dirs, audio_separator_ok);
        let rvc_fast = find_executable("rvc-fast", settings.rvc_fast.as_deref(), dirs);
        let rvc_cli = find_file(
            settings.rvc_cli_dir.as_deref(),
            &[(paths.managed_rvc_cli.clone(), Source::Managed)],
            is_rvc_cli_dir,
        );

        // Support models for rvc-fast: managed install, the voice model's own
        // folder, then rvc-fast's own default download folder.
        let mut model_dirs = vec![(paths.managed_models.clone(), Source::Managed)];
        if let Some(dir) = settings.voice_model_onnx.as_ref().and_then(|p| p.parent()) {
            model_dirs.push((dir.to_path_buf(), Source::VoiceModelFolder));
        }
        model_dirs.push((home.join(".rvc-fast").join("models"), Source::CommonLocation));
        let rmvpe_candidates: Vec<_> = model_dirs.iter().map(|(d, s)| (d.join(RMVPE_FILE), *s)).collect();
        let contentvec_candidates: Vec<_> = model_dirs
            .iter()
            .flat_map(|(d, s)| CONTENTVEC_FILES.iter().map(move |f| (d.join(f), *s)))
            .collect();
        let rmvpe = find_file(settings.rmvpe_model.as_deref(), &rmvpe_candidates, Path::is_file);
        let contentvec = find_file(settings.contentvec_model.as_deref(), &contentvec_candidates, Path::is_file);

        let mut child_dirs: Vec<PathBuf> = Vec::new();
        for l in [&ffmpeg, &audio_separator, &rvc_fast] {
            if let Some(dir) = l.path().and_then(|p| p.parent()) {
                if !child_dirs.iter().any(|d| d == dir) {
                    child_dirs.push(dir.to_path_buf());
                }
            }
        }
        for d in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"] {
            let d = PathBuf::from(d);
            if !child_dirs.contains(&d) {
                child_dirs.push(d);
            }
        }
        let child_path = std::env::join_paths(&child_dirs).unwrap_or_default();

        Environment {
            ffmpeg,
            ffprobe,
            audio_separator,
            rvc_fast,
            rvc_cli,
            rmvpe,
            contentvec,
            separator_models_dir: settings.separator_models_dir.clone().unwrap_or_else(|| paths.separator_models.clone()),
            output_dir: settings.output_dir.clone().unwrap_or_else(|| default_output_dir(home)),
            child_path,
        }
    }

    pub fn ffmpeg_blocker(&self) -> Option<String> {
        self.ffmpeg.found.is_none().then(|| {
            "ffmpeg not found. Install it with `brew install ffmpeg` (or run scripts/setup.sh), \
             or set its path in Settings."
                .to_string()
        })
    }

    pub fn separation_blocker(&self) -> Option<String> {
        if let Some(m) = self.ffmpeg_blocker() {
            return Some(m);
        }
        if self.audio_separator.found.is_some() {
            return None;
        }
        Some(match self.audio_separator.rejected.first() {
            Some((p, why)) => format!(
                "audio-separator at {} is not usable: {}. Run scripts/setup.sh, or set a newer one in Settings.",
                p.display(),
                why
            ),
            None => "audio-separator not found. Run scripts/setup.sh, or set its path in Settings.".to_string(),
        })
    }

    /// Why voice conversion cannot run right now, or `None` if it can.
    pub fn conversion_blocker(&self, settings: &Settings) -> Option<String> {
        let vm = settings.voice_model();
        if vm.is_empty() {
            return Some("Choose a voice model (.pth or .onnx) to enable conversion.".to_string());
        }
        match settings.engine {
            Engine::RvcFast => {
                if self.rvc_fast.found.is_none() {
                    return Some("The rvc-fast engine is not installed. Run scripts/setup.sh, or set its path in Settings.".to_string());
                }
                match &vm.onnx {
                    Some(p) if p.is_file() => {}
                    Some(p) => return Some(format!("Voice model not found: {}. Choose it again.", p.display())),
                    None => {
                        let pth = vm.pth.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                        return Some(format!(
                            "The fast engine needs an .onnx voice model. Convert it once with \
                             `rvc-fast convert-model \"{}\"`, then choose the .onnx, or switch the engine to rvc-cli in Settings.",
                            pth
                        ));
                    }
                }
                if self.rmvpe.found.is_none() || self.contentvec.found.is_none() {
                    return Some(
                        "Pitch / content models (rmvpe.onnx, vec-768-layer-12.onnx) not found. \
                         Run scripts/setup.sh (it runs `rvc-fast download all`), or set them in Settings."
                            .to_string(),
                    );
                }
            }
            Engine::RvcCli => {
                if self.rvc_cli.found.is_none() {
                    return Some(
                        "The optional rvc-cli engine is not installed. Run scripts/setup.sh --with-rvc-cli, \
                         set its folder in Settings, or switch back to rvc-fast."
                            .to_string(),
                    );
                }
                match &vm.pth {
                    Some(p) if p.is_file() => {}
                    Some(p) => return Some(format!("Voice model not found: {}. Choose it again.", p.display())),
                    None => {
                        return Some(
                            "rvc-cli needs the original .pth voice model. Choose the .pth, or switch the engine to rvc-fast."
                                .to_string(),
                        )
                    }
                }
            }
        }
        None
    }

    /// One Click needs separation, conversion and mixing.
    pub fn cover_blocker(&self, settings: &Settings) -> Option<String> {
        self.conversion_blocker(settings).or_else(|| self.separation_blocker())
    }

    /// One-line summary of every dependency, printed at startup for bug reports.
    pub fn summary(&self, settings: &Settings) -> String {
        let show = |name: &str, l: &Lookup| {
            let mut line = match &l.found {
                Some(r) => format!("  {:<16} {} ({})", name, r.path.display(), r.source.label()),
                None => format!("  {:<16} MISSING", name),
            };
            for (p, why) in &l.rejected {
                line.push_str(&format!("\n  {:<16} skipped {}: {}", "", p.display(), why));
            }
            line
        };
        let vm = settings.voice_model();
        let opt = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not set".into());
        [
            format!("  {:<16} {}", "engine", settings.engine.label()),
            format!("  {:<16} {}", "voice model", if vm.is_empty() { "not set".to_string() } else { opt(&vm.onnx) + " | " + &opt(&vm.pth) }),
            format!("  {:<16} {}", "voice index", opt(&vm.index)),
            show("ffmpeg", &self.ffmpeg),
            show("ffprobe", &self.ffprobe),
            show("audio-separator", &self.audio_separator),
            show("rvc-fast", &self.rvc_fast),
            show("rvc-cli", &self.rvc_cli),
            show("rmvpe", &self.rmvpe),
            show("contentvec", &self.contentvec),
            format!("  {:<16} {}", "output dir", self.output_dir.display()),
        ]
        .join("\n")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// TESTS
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Self-cleaning scratch directory (avoids a dev-dependency on tempfile).
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Scratch {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "vokl-test-{}-{}-{}",
                tag,
                std::process::id(),
                N.fetch_add(1, Ordering::SeqCst)
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Scratch(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn touch(p: &Path) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, b"x").unwrap();
    }

    fn touch_exe(p: &Path) {
        touch(p);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn settings_round_trip_and_defaults() {
        let s = Scratch::new("settings");
        let file = s.path().join("nested").join(SETTINGS_FILE);
        let (loaded, warn) = Settings::load(&file);
        assert_eq!(loaded, Settings::default());
        assert!(warn.is_none());

        let mut settings = Settings::default();
        settings.engine = Engine::RvcCli;
        settings.ffmpeg = Some(PathBuf::from("/x/ffmpeg"));
        settings.save(&file).unwrap();
        let (again, warn) = Settings::load(&file);
        assert!(warn.is_none());
        assert_eq!(again, settings);
        assert!(!file.with_extension("json.tmp").exists());
    }

    #[test]
    fn settings_tolerate_unknown_and_missing_keys() {
        let s = Scratch::new("compat");
        let file = s.path().join(SETTINGS_FILE);
        fs::write(&file, r#"{"engine":"rvc-cli","some_future_key":1}"#).unwrap();
        let (loaded, warn) = Settings::load(&file);
        assert!(warn.is_none());
        assert_eq!(loaded.engine, Engine::RvcCli);
        assert_eq!(loaded.voice_model_onnx, None);
    }

    #[test]
    fn corrupt_settings_are_backed_up_not_lost() {
        let s = Scratch::new("corrupt");
        let file = s.path().join(SETTINGS_FILE);
        fs::write(&file, "{ not json").unwrap();
        let (loaded, warn) = Settings::load(&file);
        assert_eq!(loaded, Settings::default());
        assert!(warn.unwrap().contains("unreadable"));
        assert_eq!(fs::read_to_string(file.with_extension("json.bad")).unwrap(), "{ not json");
    }

    #[test]
    fn default_settings_have_no_voice_model_and_block_conversion() {
        let s = Scratch::new("blocked");
        let paths = AppPaths::new(s.path().join("data"));
        let settings = Settings::default();
        let env = Environment::detect(&settings, &paths, &SearchDirs::default(), s.path());
        let msg = env.conversion_blocker(&settings).unwrap();
        assert!(msg.contains("Choose a voice model (.pth or .onnx)"), "{}", msg);
    }

    #[test]
    fn data_dir_env_override_and_default() {
        let home = Path::new("/home/someone");
        let (d, is_default) = resolve_data_dir(Some(OsString::from("/tmp/vokl-x")), home);
        assert_eq!(d, PathBuf::from("/tmp/vokl-x"));
        assert!(!is_default);
        let (d, is_default) = resolve_data_dir(Some(OsString::new()), home);
        assert!(is_default);
        assert_eq!(d, default_data_dir(home));
        assert!(d.ends_with(if cfg!(target_os = "macos") { "Application Support/VOKL" } else { ".local/share/vokl" }));
    }

    #[test]
    fn executable_resolution_order() {
        let s = Scratch::new("exe");
        let managed = s.path().join("managed");
        let on_path = s.path().join("pathdir");
        let common = s.path().join("common");
        let dirs = SearchDirs { managed_bin: managed.clone(), path_dirs: vec![on_path.clone()], common_dirs: vec![common.clone()] };

        assert_eq!(find_executable("tool", None, &dirs).found, None);

        touch_exe(&common.join("tool"));
        assert_eq!(find_executable("tool", None, &dirs).found.unwrap().source, Source::CommonLocation);

        touch_exe(&on_path.join("tool"));
        assert_eq!(find_executable("tool", None, &dirs).found.unwrap().source, Source::Path);

        touch_exe(&managed.join("tool"));
        let r = find_executable("tool", None, &dirs).found.unwrap();
        assert_eq!((r.source, r.path), (Source::Managed, managed.join("tool")));

        let custom = s.path().join("custom").join("tool");
        touch_exe(&custom);
        let r = find_executable("tool", Some(&custom), &dirs);
        assert_eq!(r.found.unwrap().source, Source::Settings);
        assert!(r.configured_missing.is_none());
    }

    #[test]
    fn stale_configured_path_falls_back_and_is_reported() {
        let s = Scratch::new("stale");
        let managed = s.path().join("managed");
        touch_exe(&managed.join("ffmpeg"));
        let dirs = SearchDirs { managed_bin: managed, ..Default::default() };
        let gone = s.path().join("gone").join("ffmpeg");
        let r = find_executable("ffmpeg", Some(&gone), &dirs);
        assert_eq!(r.found.unwrap().source, Source::Managed);
        assert_eq!(r.configured_missing, Some(gone));
    }

    #[cfg(unix)]
    #[test]
    fn non_executable_files_are_ignored() {
        let s = Scratch::new("noexec");
        touch(&s.path().join("bin").join("ffmpeg"));
        let dirs = SearchDirs { path_dirs: vec![s.path().join("bin")], ..Default::default() };
        assert!(find_executable("ffmpeg", None, &dirs).found.is_none());
    }

    #[test]
    fn voice_model_companions_are_found() {
        let s = Scratch::new("voice");
        let dir = s.path().join("singer");
        let pth = dir.join("singer.pth");
        touch(&pth);
        touch(&dir.join("singer.onnx"));
        touch(&dir.join("added_IVF256_Flat_nprobe_1_singer_v2.index"));
        touch(&dir.join("unrelated_other_v2.index"));

        let vm = VoiceModel::from_choice(&pth);
        assert_eq!(vm.pth, Some(pth.clone()));
        assert_eq!(vm.onnx, Some(dir.join("singer.onnx")));
        assert_eq!(vm.index, Some(dir.join("added_IVF256_Flat_nprobe_1_singer_v2.index")));
        assert_eq!(vm.display_name().as_deref(), Some("singer"));

        let mut settings = Settings::default();
        settings.set_voice_model(&dir.join("singer.onnx"));
        assert_eq!(settings.voice_model_pth, Some(pth));
        settings.clear_voice_model();
        assert!(settings.voice_model().is_empty());
    }

    #[test]
    fn single_index_in_folder_is_used_even_without_name_match() {
        let s = Scratch::new("index");
        let onnx = s.path().join("voice.onnx");
        touch(&onnx);
        touch(&s.path().join("trained.index"));
        assert_eq!(find_index_for(&onnx), Some(s.path().join("trained.index")));
        touch(&s.path().join("second.index"));
        assert_eq!(find_index_for(&onnx), None);
    }

    #[test]
    fn engine_specific_blockers() {
        let s = Scratch::new("engine");
        let paths = AppPaths::new(s.path().join("data"));
        let pth = s.path().join("v").join("voice.pth");
        touch(&pth);
        let mut settings = Settings::default();
        settings.set_voice_model(&pth);

        // rvc-fast installed but only a .pth chosen: explain how to convert.
        touch_exe(&paths.managed_bin.join("rvc-fast"));
        let env = Environment::detect(&settings, &paths, &SearchDirs::from_system(&paths, None, s.path()), s.path());
        let msg = env.conversion_blocker(&settings).unwrap();
        assert!(msg.contains("rvc-fast convert-model"), "{}", msg);

        // Add the ONNX and support models in the managed folder: ready.
        let onnx = pth.with_extension("onnx");
        touch(&onnx);
        settings.set_voice_model(&onnx);
        touch(&paths.managed_models.join(RMVPE_FILE));
        touch(&paths.managed_models.join(CONTENTVEC_FILES[0]));
        let env = Environment::detect(&settings, &paths, &SearchDirs::from_system(&paths, None, s.path()), s.path());
        assert_eq!(env.conversion_blocker(&settings), None);
        assert_eq!(env.rmvpe.found.as_ref().unwrap().source, Source::Managed);

        // Switching to rvc-cli without installing it explains the setup flag.
        settings.engine = Engine::RvcCli;
        let env = Environment::detect(&settings, &paths, &SearchDirs::from_system(&paths, None, s.path()), s.path());
        assert!(env.conversion_blocker(&settings).unwrap().contains("--with-rvc-cli"));

        touch(&paths.managed_rvc_cli.join("rvc_cli.py"));
        touch(&paths.managed_rvc_cli.join("venv").join("bin").join("python"));
        let env = Environment::detect(&settings, &paths, &SearchDirs::from_system(&paths, None, s.path()), s.path());
        assert_eq!(env.conversion_blocker(&settings), None);
    }

    #[test]
    fn support_models_found_next_to_voice_model() {
        let s = Scratch::new("support");
        let paths = AppPaths::new(s.path().join("data"));
        let models = s.path().join("my-models");
        touch(&models.join("voice.onnx"));
        touch(&models.join(RMVPE_FILE));
        touch(&models.join("vec-768-layer-12_fp16.onnx"));
        let mut settings = Settings::default();
        settings.set_voice_model(&models.join("voice.onnx"));
        let env = Environment::detect(&settings, &paths, &SearchDirs::default(), s.path());
        assert_eq!(env.rmvpe.found.unwrap().source, Source::VoiceModelFolder);
        assert_eq!(env.contentvec.path(), Some(models.join("vec-768-layer-12_fp16.onnx").as_path()));
    }

    #[test]
    fn ffmpeg_missing_blocks_separation_with_fix_hint() {
        let s = Scratch::new("ffmpeg");
        let paths = AppPaths::new(s.path().join("data"));
        let env = Environment::detect(&Settings::default(), &paths, &SearchDirs::default(), s.path());
        assert!(env.separation_blocker().unwrap().contains("brew install ffmpeg"));
    }

    #[test]
    fn legacy_dir_is_moved_when_new_dir_absent() {
        let s = Scratch::new("migrate-move");
        let legacy = s.path().join("RVC Studio");
        touch(&legacy.join("assets").join("a.png"));
        touch(&legacy.join("temp").join("junk.wav"));
        touch(&legacy.join("temp").join("unexpected").join("keep.txt"));
        let new_dir = s.path().join("Support").join("VOKL");

        let out = migrate_legacy_data(&[legacy.clone()], &new_dir);
        assert_eq!(out, vec![MigrationOutcome::Moved { from: legacy.clone() }]);
        assert!(new_dir.join("assets").join("a.png").is_file());
        assert!(!new_dir.join("temp").join("junk.wav").exists(), "temp files are not migrated");
        // Folders inside the legacy temp are never deleted (moved along instead).
        assert!(new_dir.join("temp").join("unexpected").join("keep.txt").is_file());
        assert!(!legacy.exists());

        // Running again is a no-op.
        assert!(migrate_legacy_data(&[legacy], &new_dir).is_empty());
    }

    #[test]
    fn legacy_dir_merge_never_overwrites() {
        let s = Scratch::new("migrate-merge");
        let legacy = s.path().join("old");
        let new_dir = s.path().join("new");
        fs::create_dir_all(&new_dir).unwrap();
        fs::write(new_dir.join(SETTINGS_FILE), "new").unwrap();
        fs::create_dir_all(&legacy).unwrap();
        fs::write(legacy.join(SETTINGS_FILE), "old").unwrap();
        touch(&legacy.join("assets").join("b.png"));

        let out = migrate_legacy_data(&[legacy.clone()], &new_dir);
        assert_eq!(out, vec![MigrationOutcome::Merged { from: legacy.clone(), moved: 1 }]);
        assert_eq!(fs::read_to_string(new_dir.join(SETTINGS_FILE)).unwrap(), "new");
        assert!(new_dir.join("assets").join("b.png").is_file());
        // The conflicting file stays in the legacy folder rather than being lost.
        assert_eq!(fs::read_to_string(legacy.join(SETTINGS_FILE)).unwrap(), "old");
    }

    /// Fake a pip-installed console script inside a venv-like prefix.
    fn fake_python_tool(prefix: &Path, name: &str, dist: &str, version: &str) -> PathBuf {
        let bin = prefix.join("bin");
        let python = bin.join("python3.11");
        touch_exe(&python);
        let script = bin.join(name);
        fs::write(&script, format!("#!{}\nimport sys\n", python.display())).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let info = prefix.join("lib").join("python3.11").join("site-packages").join(format!("{}-{}.dist-info", dist, version));
        fs::create_dir_all(info).unwrap();
        script
    }

    #[test]
    fn version_comparison() {
        assert!(version_at_least("0.41.0", "0.41.0"));
        assert!(version_at_least("0.41.1", "0.41.0"));
        assert!(version_at_least("1.0", "0.41.0"));
        assert!(!version_at_least("0.16.4", "0.41.0"));
        assert!(!version_at_least("0.40.9", "0.41"));
        assert!(version_at_least("0.41.0rc1", "0.41.0"));
    }

    #[test]
    fn reads_dist_version_next_to_interpreter() {
        let s = Scratch::new("distver");
        let script = fake_python_tool(&s.path().join("env"), "audio-separator", "audio_separator", "0.41.0");
        assert_eq!(python_dist_version(&script, "audio-separator").as_deref(), Some("0.41.0"));
        let env_script = s.path().join("other");
        fs::write(&env_script, "#!/usr/bin/env python3\n").unwrap();
        assert_eq!(python_dist_version(&env_script, "audio-separator"), None);
    }

    #[test]
    fn old_audio_separator_is_skipped_for_a_newer_one() {
        let s = Scratch::new("oldsep");
        let old = fake_python_tool(&s.path().join("brew"), "audio-separator", "audio_separator", "0.16.4");
        let new = fake_python_tool(&s.path().join("framework"), "audio-separator", "audio_separator", "0.41.0");
        let dirs = SearchDirs {
            common_dirs: vec![old.parent().unwrap().to_path_buf(), new.parent().unwrap().to_path_buf()],
            ..Default::default()
        };
        let l = find_executable_checked("audio-separator", None, &dirs, audio_separator_ok);
        assert_eq!(l.found.unwrap().path, new);
        assert_eq!(l.rejected.len(), 1);
        assert!(l.rejected[0].1.contains("0.16.4"));

        // Only the old one: not used, and the blocker says why.
        let dirs = SearchDirs { common_dirs: vec![old.parent().unwrap().to_path_buf()], ..Default::default() };
        let paths = AppPaths::new(s.path().join("data"));
        let mut settings = Settings::default();
        let ffmpeg_dir = s.path().join("ff");
        touch_exe(&ffmpeg_dir.join("ffmpeg"));
        settings.ffmpeg = Some(ffmpeg_dir.join("ffmpeg"));
        let env = Environment::detect(&settings, &paths, &dirs, s.path());
        let msg = env.separation_blocker().unwrap();
        assert!(msg.contains("too old"), "{}", msg);

        // An explicitly configured path is honored even if old.
        settings.audio_separator = Some(old.clone());
        let env = Environment::detect(&settings, &paths, &dirs, s.path());
        assert_eq!(env.audio_separator.path(), Some(old.as_path()));
    }

    #[test]
    fn versioned_dirs_sort_newest_first() {
        let s = Scratch::new("versions");
        for v in ["3.9", "3.12", "3.10", "Current"] {
            fs::create_dir_all(s.path().join(v).join("bin")).unwrap();
        }
        let got = versioned_subdirs(s.path(), "bin");
        let names: Vec<_> = got.iter().map(|p| p.parent().unwrap().file_name().unwrap().to_string_lossy().to_string()).collect();
        assert_eq!(names, vec!["3.12", "3.10", "3.9"]);
    }
}
