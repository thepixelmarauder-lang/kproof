#![forbid(unsafe_code)]

use kproof_spec::{
    composite_cache_key, sha256_bytes, sha256_json, CandidateArtifact, Contract, DiagCode,
    Diagnostic, ProofMap, VerificationCertificate, POLICY_VERSION,
};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static PLAYBOOK_LOCK: Mutex<()> = Mutex::new(());

/// Maximum on-disk cache / playbook JSON file size read into memory (16 MiB).
const MAX_CACHE_FILE_BYTES: u64 = 16 * 1024 * 1024;

fn is_valid_cache_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT (0x0400) catches NTFS junctions and mount points.
        if (meta.file_attributes() & 0x0400) != 0 {
            return true;
        }
    }
    false
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<Option<Vec<u8>>, Diagnostic> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT: open symlink/junction itself instead of following it.
        opts.custom_flags(0x0020_0000);
    }
    let file = match opts.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("refusing or failing to open cache entry '{}': {e}", path.display()),
                Some("ensure cache entry is a regular file (not a symlink or FIFO)"),
            ));
        }
    };
    let fd_meta = file.metadata().map_err(|e| {
        Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!("failed to inspect opened cache entry '{}': {e}", path.display()),
            None,
        )
    })?;
    if is_symlink_or_reparse_point(&fd_meta) || !fd_meta.file_type().is_file() {
        return Err(Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!("refusing to read non-regular or symlink cache entry '{}'", path.display()),
            Some("remove symlinks/special files from the cache directory"),
        ));
    }
    let mut raw = Vec::new();
    file.take(max_bytes + 1).read_to_end(&mut raw).map_err(|e| {
        Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!("failed to read cache entry '{}': {e}", path.display()),
            None,
        )
    })?;
    if raw.len() as u64 > max_bytes {
        return Err(Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!(
                "cache entry '{}' exceeds maximum allowed size ({max_bytes} bytes)",
                path.display()
            ),
            Some("delete oversized cache file and re-verify"),
        ));
    }
    Ok(Some(raw))
}

fn is_transient_win_rename_err(e: &std::io::Error) -> bool {
    if e.kind() == std::io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_SHARING_VIOLATION (32) and ERROR_LOCK_VIOLATION (33)
        if matches!(e.raw_os_error(), Some(32 | 33)) {
            return true;
        }
    }
    false
}

fn write_atomic_exclusive(root: &Path, target: &Path, prefix: &str, payload: &[u8]) -> Result<(), Diagnostic> {
    if let Ok(m) = fs::symlink_metadata(target) {
        if is_symlink_or_reparse_point(&m) {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("refusing to overwrite symlink cache target '{}'", target.display()),
                None,
            ));
        }
    }
    let mut tmp_path = PathBuf::new();
    let mut created_file = None;
    let mut create_err = None;
    for _ in 0..8u32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let nonce_input = format!("{}:{}:{}:{prefix}", std::process::id(), seq, nanos);
        let nonce = &sha256_bytes(nonce_input.as_bytes())[..24];
        let cand = root.join(format!("{prefix}.{nonce}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&cand) {
            Ok(f) => {
                tmp_path = cand;
                created_file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                create_err = Some(e);
            }
            Err(e) => {
                create_err = Some(e);
                break;
            }
        }
    }
    let mut f = created_file.ok_or_else(|| {
        Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!(
                "failed to create temp cache file: {}",
                create_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "nonce collision".into())
            ),
            None,
        )
    })?;
    if let Err(e) = f.write_all(payload).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(&tmp_path);
        return Err(Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!("failed to write temp cache entry: {e}"),
            None,
        ));
    }
    drop(f);
    let mut last_err = None;
    for attempt in 0..25u32 {
        match fs::rename(&tmp_path, target) {
            Ok(()) => {
                last_err = None;
                break;
            }
            Err(e) if is_transient_win_rename_err(&e) && attempt < 24 => {
                last_err = Some(e);
                let delay_ms = (5u64.saturating_add(u64::from(attempt) * 2)).min(25);
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            Err(e) => {
                last_err = Some(e);
                break;
            }
        }
    }
    if let Some(e) = last_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(Diagnostic::simple(
            DiagCode::CacheIntegrityError,
            format!("failed to commit cache entry: {e}"),
            None,
        ));
    }
    Ok(())
}

fn cert_matches_verified(stored: &VerificationCertificate, fresh: &VerificationCertificate) -> bool {
    stored.cache_key == fresh.cache_key
        && stored.code_sha256 == fresh.code_sha256
        && stored.contract_sha256 == fresh.contract_sha256
        && stored.proof_sha256 == fresh.proof_sha256
        && stored.policy_version == fresh.policy_version
        && stored.arch == fresh.arch
        && stored.abi == fresh.abi
        && stored.required_features == fresh.required_features
        && stored.instruction_count == fresh.instruction_count
        && stored.code_bytes == fresh.code_bytes
        && stored.loop_count == fresh.loop_count
        && stored.safety == fresh.safety
        && stored.termination == fresh.termination
        && stored.equivalence == fresh.equivalence
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub workload_size: usize,
    pub verified_ns_per_iter: f64,
    pub baseline_ns_per_iter: f64,
    pub speedup_vs_baseline: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredModule {
    pub certificate: VerificationCertificate,
    pub artifact: CandidateArtifact,
    #[serde(default)]
    pub benchmarks: Vec<BenchmarkRecord>,
}

/// CPU-keyed winning kernel pattern saved in Playbook Memory so future `kproof eval` / `kproof optimize`
/// runs (and AI agents) automatically retrieve proven fast idioms for the current hardware.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybookEntry {
    pub cache_key: String,
    pub kernel_name: String,
    pub family: String,
    pub host_arch: String,
    pub abi: String,
    pub required_features: Vec<String>,
    pub workload_size: usize,
    pub verified_ns: f64,
    pub speedup_vs_sse2: f64,
    pub speedup_vs_avx2: f64,
    pub speedup_vs_avx512: f64,
    pub kasm_text: String,
}

#[derive(Debug, Clone)]
pub struct CacheLookupOutcome {
    pub certificate: VerificationCertificate,
    pub cache_hit: bool,
    pub elapsed_ns: u64,
}

/// Content-addressed local store for verified native modules.
/// Cache hits are valid ONLY when exact bytes, contract, proof map, ABI, and `POLICY_VERSION` match.
pub struct VerifiedStore {
    root: PathBuf,
}

impl VerifiedStore {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Diagnostic> {
        let root = dir.as_ref().to_path_buf();
        if let Ok(meta) = fs::symlink_metadata(&root) {
            if is_symlink_or_reparse_point(&meta) {
                return Err(Diagnostic::simple(
                    DiagCode::CacheIntegrityError,
                    format!("refusing to open symlink cache root '{}'", root.display()),
                    Some("use a regular directory for the verified cache root"),
                ));
            }
        }
        fs::create_dir_all(&root).map_err(|e| {
            Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("failed to create cache directory '{}': {e}", root.display()),
                None,
            )
        })?;
        Ok(Self { root })
    }

    /// Return a validated path under `self.root` for a 64-char lowercase hex SHA-256 `cache_key`.
    pub fn try_entry_path(&self, cache_key: &str) -> Result<PathBuf, Diagnostic> {
        if !is_valid_cache_key(cache_key) {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("invalid cache key '{cache_key}': expected 64 lowercase hex characters"),
                Some("pass a SHA-256 hex digest computed by composite_cache_key"),
            ));
        }
        Ok(self.root.join(format!("{cache_key}.json")))
    }

    /// Return the path for `cache_key` strictly inside `self.root` (rejects path traversal).
    pub fn entry_path(&self, cache_key: &str) -> PathBuf {
        if is_valid_cache_key(cache_key) {
            self.root.join(format!("{cache_key}.json"))
        } else {
            // Defense-in-depth: hash any non-canonical key so callers can never traverse outside `self.root`.
            let safe = sha256_bytes(cache_key.as_bytes());
            self.root.join(format!("invalid_{safe}.json"))
        }
    }

    fn put_verified_inner(
        &self,
        artifact: &CandidateArtifact,
        cert: &VerificationCertificate,
    ) -> Result<PathBuf, Diagnostic> {
        let stored = StoredModule {
            certificate: cert.clone(),
            artifact: artifact.clone(),
            benchmarks: Vec::new(),
        };
        let path = self.try_entry_path(&cert.cache_key)?;
        let payload = serde_json::to_vec_pretty(&stored).map_err(|e| {
            Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("failed to serialize cached module: {e}"),
                None,
            )
        })?;
        if payload.len() as u64 > MAX_CACHE_FILE_BYTES {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!(
                    "serialized cache entry ({} bytes) exceeds limit ({MAX_CACHE_FILE_BYTES} bytes)",
                    payload.len()
                ),
                None,
            ));
        }
        write_atomic_exclusive(&self.root, &path, &cert.cache_key, &payload)?;
        Ok(path)
    }

    /// Persist a freshly verified module atomically after re-checking TCB verification & certificate fields.
    pub fn put(
        &self,
        artifact: &CandidateArtifact,
        cert: &VerificationCertificate,
    ) -> Result<PathBuf, Diagnostic> {
        let code = artifact.decode_bytes()?;
        let fresh = kproof_verify::verify(&code, &artifact.contract, &artifact.proof_map)?;
        if !cert_matches_verified(cert, &fresh) || cert.policy_version != POLICY_VERSION {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                "refusing to cache module whose certificate does not match exact verified artifact/policy",
                Some("re-run `kproof-verify` before inserting into cache"),
            ));
        }
        self.put_verified_inner(artifact, cert)
    }

    /// Look up and strictly integrity-check a cached verified module.
    /// Always re-verifies the module through `kproof_verify::verify` so an unauthenticated on-disk
    /// file can NEVER forge a verification acceptance. Returns `Ok(None)` on cache miss; returns
    /// `Err(CacheIntegrityError)` if the cache entry on disk has been tampered with or no longer
    /// matches the current verifier policy/hashes.
    pub fn get_checked(
        &self,
        code: &[u8],
        contract: &Contract,
        proof_map: &ProofMap,
    ) -> Result<Option<StoredModule>, Diagnostic> {
        contract.validate()?;
        let key = composite_cache_key(code, contract, proof_map);
        let path = self.entry_path(&key);
        let Some(raw) = read_bounded_regular_file(&path, MAX_CACHE_FILE_BYTES)? else {
            return Ok(None);
        };

        let stored: StoredModule = serde_json::from_slice(&raw).map_err(|e| {
            Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("corrupted cache JSON at '{}': {e}", path.display()),
                Some("delete corrupted cache file and re-verify"),
            )
        })?;

        let stored_code = stored.artifact.decode_bytes()?;
        let expected_code_hash = sha256_bytes(code);
        let expected_contract_hash = sha256_json(contract);
        let expected_proof_hash = sha256_json(proof_map);

        let intact = stored.certificate.cache_key == key
            && stored.certificate.policy_version == POLICY_VERSION
            && stored.certificate.arch == contract.arch()
            && stored.artifact.arch == contract.arch()
            && stored.certificate.abi == contract.abi
            && stored.certificate.code_sha256 == expected_code_hash
            && stored.certificate.contract_sha256 == expected_contract_hash
            && stored.certificate.proof_sha256 == expected_proof_hash
            && stored_code == code
            && stored.artifact.contract == *contract
            && stored.artifact.proof_map == *proof_map;

        if !intact {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!(
                    "cache integrity check failed for key '{key}': bytes, contract, proof, or policy mismatch"
                ),
                Some("evict tampered/stale cache entry and re-verify from source"),
            ));
        }

        // Security boundary: NEVER trust an unauthenticated disk cache file without running the TCB verifier.
        let fresh = kproof_verify::verify(code, contract, proof_map)?;
        if !cert_matches_verified(&stored.certificate, &fresh) {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!(
                    "cached certificate metadata for key '{key}' disagrees with live TCB verification"
                ),
                Some("evict tampered cache entry and re-verify from source"),
            ));
        }

        Ok(Some(stored))
    }

    /// Verify through `kproof_verify::verify` (always, even on cache hit) and populate/validate the
    /// local content-addressed store.
    pub fn verify_or_load(
        &self,
        code: &[u8],
        contract: &Contract,
        proof_map: &ProofMap,
    ) -> Result<CacheLookupOutcome, Diagnostic> {
        let t0 = Instant::now();
        if let Some(stored) = self.get_checked(code, contract, proof_map)? {
            return Ok(CacheLookupOutcome {
                certificate: stored.certificate,
                cache_hit: true,
                elapsed_ns: t0.elapsed().as_nanos() as u64,
            });
        }
        let cert = kproof_verify::verify(code, contract, proof_map)?;
        let artifact = CandidateArtifact::from_bytes(contract.clone(), code, proof_map.clone());
        self.put_verified_inner(&artifact, &cert)?;
        Ok(CacheLookupOutcome {
            certificate: cert,
            cache_hit: false,
            elapsed_ns: t0.elapsed().as_nanos() as u64,
        })
    }

    pub fn playbook_path(&self) -> PathBuf {
        self.root.join("playbook.json")
    }

    /// Load all recorded winning Playbook entries from `<cache_dir>/playbook.json`.
    pub fn load_playbook(&self) -> Vec<PlaybookEntry> {
        let path = self.playbook_path();
        let Ok(Some(raw)) = read_bounded_regular_file(&path, MAX_CACHE_FILE_BYTES) else {
            return Vec::new();
        };
        serde_json::from_slice(&raw).unwrap_or_default()
    }

    /// Record or update a verified Playbook winner atomically, keeping entries ranked fastest-first.
    /// Serialized via process mutex + cross-process lockfile, rejects non-finite metrics, and
    /// refuses to wipe an existing oversized/corrupt playbook file.
    pub fn record_playbook(&self, entry: PlaybookEntry) -> Result<usize, Diagnostic> {
        if !entry.verified_ns.is_finite()
            || entry.verified_ns < 0.0
            || !entry.speedup_vs_sse2.is_finite()
            || entry.speedup_vs_sse2 < 0.0
            || !entry.speedup_vs_avx2.is_finite()
            || entry.speedup_vs_avx2 < 0.0
            || !entry.speedup_vs_avx512.is_finite()
            || entry.speedup_vs_avx512 < 0.0
        {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                "refusing to record PlaybookEntry with non-finite or negative timing/speedup metrics",
                Some("ensure verified_ns >= 0 and all speedup fields are finite non-negative f64 values"),
            ));
        }
        if !is_valid_cache_key(&entry.cache_key)
            || entry.kasm_text.len() > 2 * 1024 * 1024
        {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                "refusing to record PlaybookEntry with invalid cache_key or oversized kasm_text",
                Some("cache_key must be a 64-character lowercase SHA-256 hex digest"),
            ));
        }
        let _guard = PLAYBOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let lock_path = self.root.join("playbook.lock");
        let lock_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let lock_token = format!(
            "{}:{}:{}\n",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed),
            lock_nanos
        );
        let mut acquired_lock = false;
        let mut last_lock_err: Option<std::io::Error> = None;
        for attempt in 0..400u32 {
            let mut lopts = OpenOptions::new();
            lopts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                lopts.mode(0o600);
            }
            match lopts.open(&lock_path) {
                Ok(mut f) => {
                    let _ = f.write_all(lock_token.as_bytes());
                    let _ = f.flush();
                    acquired_lock = true;
                    break;
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        || is_transient_win_rename_err(&e) =>
                {
                    // Reject symlink/reparse-point lock files immediately (prevents dangling-symlink DoS).
                    if let Ok(sm) = fs::symlink_metadata(&lock_path) {
                        if is_symlink_or_reparse_point(&sm) {
                            return Err(Diagnostic::simple(
                                DiagCode::CacheIntegrityError,
                                format!("refusing to use symlink playbook lock '{}'", lock_path.display()),
                                Some("remove symlink playbook.lock from the cache directory"),
                            ));
                        }
                        // Claim stale regular locks (> 30s) via atomic rename before removal.
                        if attempt == 200 {
                            if let Ok(mod_t) = sm.modified() {
                                if mod_t.elapsed().map_or(false, |d| d.as_secs() >= 30) {
                                    let stale_claim = self.root.join(format!(
                                        "playbook.lock.stale.{}.{}",
                                        std::process::id(),
                                        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
                                    ));
                                    if fs::rename(&lock_path, &stale_claim).is_ok() {
                                        let _ = fs::remove_file(&stale_claim);
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    last_lock_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => {
                    last_lock_err = Some(e);
                    break;
                }
            }
        }
        if !acquired_lock {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!(
                    "failed to acquire playbook lock '{}': {}",
                    lock_path.display(),
                    last_lock_err
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| "lock timeout".into())
                ),
                Some("remove stale playbook.lock if no writer process is active"),
            ));
        }
        struct LockFileGuard {
            path: Option<PathBuf>,
            token: Vec<u8>,
        }
        impl Drop for LockFileGuard {
            fn drop(&mut self) {
                if let Some(p) = self.path.take() {
                    if let Ok(Some(cur)) = read_bounded_regular_file(&p, 256) {
                        if cur == self.token {
                            let _ = fs::remove_file(p);
                        }
                    }
                }
            }
        }
        let _cross_proc = LockFileGuard {
            path: Some(lock_path),
            token: lock_token.into_bytes(),
        };
        let path = self.playbook_path();
        let mut list: Vec<PlaybookEntry> = match read_bounded_regular_file(&path, MAX_CACHE_FILE_BYTES)? {
            None => Vec::new(),
            Some(raw) => serde_json::from_slice(&raw).map_err(|e| {
                Diagnostic::simple(
                    DiagCode::CacheIntegrityError,
                    format!("refusing to overwrite malformed playbook '{}': {e}", path.display()),
                    Some("repair or delete corrupt playbook.json before recording new entries"),
                )
            })?,
        };
        if let Some(pos) = list
            .iter()
            .position(|e| e.cache_key == entry.cache_key && e.workload_size == entry.workload_size)
        {
            if entry.verified_ns < list[pos].verified_ns {
                list[pos] = entry.clone();
            }
        } else {
            list.push(entry.clone());
        }
        list.sort_by(|a, b| {
            a.family
                .cmp(&b.family)
                .then_with(|| a.verified_ns.total_cmp(&b.verified_ns))
        });

        let rank = list
            .iter()
            .filter(|e| e.family == entry.family && e.workload_size == entry.workload_size)
            .position(|e| e.cache_key == entry.cache_key)
            .map(|i| i + 1)
            .unwrap_or(1);

        let payload = serde_json::to_vec_pretty(&list).map_err(|e| {
            Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!("failed to serialize playbook: {e}"),
                None,
            )
        })?;
        if payload.len() as u64 > MAX_CACHE_FILE_BYTES {
            return Err(Diagnostic::simple(
                DiagCode::CacheIntegrityError,
                format!(
                    "serialized playbook ({} bytes) exceeds maximum allowed size ({MAX_CACHE_FILE_BYTES} bytes)",
                    payload.len()
                ),
                Some("prune stale entries from playbook.json"),
            ));
        }
        write_atomic_exclusive(&self.root, &path, "playbook", &payload)?;
        Ok(rank)
    }

    /// Return the top `limit` fastest Playbook entries for a given kernel family (or all families if `None`).
    pub fn top_playbook(&self, family: Option<&str>, limit: usize) -> Vec<PlaybookEntry> {
        let mut items: Vec<PlaybookEntry> = self
            .load_playbook()
            .into_iter()
            .filter(|e| family.map_or(true, |f| e.family == f))
            .collect();
        items.sort_by(|a, b| a.verified_ns.total_cmp(&b.verified_ns));
        items.truncate(limit);
        items
    }

    /// Return the top `limit` fastest Playbook entries compatible with a specific host `(arch, abi, features)`.
    pub fn top_playbook_for_host(
        &self,
        family: Option<&str>,
        host_arch: &str,
        abi: &str,
        available_features: &[String],
        limit: usize,
    ) -> Vec<PlaybookEntry> {
        let mut items: Vec<PlaybookEntry> = self
            .load_playbook()
            .into_iter()
            .filter(|e| {
                family.map_or(true, |f| e.family == f)
                    && e.host_arch.eq_ignore_ascii_case(host_arch)
                    && e.abi.eq_ignore_ascii_case(abi)
                    && e.required_features.iter().all(|req| {
                        available_features
                            .iter()
                            .any(|avail| avail.eq_ignore_ascii_case(req))
                    })
            })
            .collect();
        items.sort_by(|a, b| a.verified_ns.total_cmp(&b.verified_ns));
        items.truncate(limit);
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kproof_spec::{Abi, EquivalenceStatus, FpPolicy, ReturnDecl, SafetyStatus, TerminationStatus};

    #[test]
    fn planted_forged_cache_entry_with_unverified_shellcode_is_rejected() {
        let tmp = std::env::temp_dir().join(format!("kproof_store_audit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = VerifiedStore::open(&tmp).expect("open store");
        let code = vec![0x0F, 0x05, 0xC3]; // syscall; ret (forbidden!)
        let contract = Contract {
            name: "forged_syscall".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let proof = ProofMap::default();
        let key = composite_cache_key(&code, &contract, &proof);
        let forged_cert = VerificationCertificate {
            cache_key: key.clone(),
            code_sha256: sha256_bytes(&code),
            contract_sha256: sha256_json(&contract),
            proof_sha256: sha256_json(&proof),
            policy_version: POLICY_VERSION.to_string(),
            arch: contract.arch(),
            abi: contract.abi,
            required_features: vec![],
            instruction_count: 2,
            code_bytes: code.len(),
            loop_count: 0,
            safety: SafetyStatus::Proven,
            termination: TerminationStatus::Proven,
            equivalence: EquivalenceStatus::Unchecked,
        };
        let stored = StoredModule {
            certificate: forged_cert.clone(),
            artifact: CandidateArtifact::from_bytes(contract.clone(), &code, proof.clone()),
            benchmarks: vec![],
        };
        // Plant directly onto disk bypassing `put()`
        let path = store.try_entry_path(&key).unwrap();
        fs::write(&path, serde_json::to_vec(&stored).unwrap()).unwrap();

        // Both `get_checked` and `verify_or_load` MUST reject the forged shellcode via live TCB verification!
        assert!(store.get_checked(&code, &contract, &proof).is_err());
        assert!(store.verify_or_load(&code, &contract, &proof).is_err());
        assert!(store.put(&stored.artifact, &forged_cert).is_err());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn forged_certificate_equivalence_and_corrupt_playbook_are_rejected() {
        let tmp = std::env::temp_dir().join(format!("kproof_store_audit2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = VerifiedStore::open(&tmp).expect("open store");

        // 1. Valid `xor eax, eax; ret` kernel, but forged `EquivalenceStatus::DiffTested` in stored certificate
        let code = vec![0x31, 0xC0, 0xC3];
        let contract = Contract {
            name: "valid_zero".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let proof = ProofMap::default();
        let fresh_cert = kproof_verify::verify(&code, &contract, &proof).expect("verify trivial");
        assert_eq!(fresh_cert.equivalence, EquivalenceStatus::Unchecked);

        let mut forged_cert = fresh_cert.clone();
        forged_cert.equivalence = EquivalenceStatus::DiffTested {
            cases: 9999,
            seed: 42,
        };
        let artifact = CandidateArtifact::from_bytes(contract.clone(), &code, proof.clone());
        assert!(
            store.put(&artifact, &forged_cert).is_err(),
            "put() must reject forged EquivalenceStatus"
        );
        let stored = StoredModule {
            certificate: forged_cert,
            artifact,
            benchmarks: vec![],
        };
        let path = store.try_entry_path(&fresh_cert.cache_key).unwrap();
        fs::write(&path, serde_json::to_vec(&stored).unwrap()).unwrap();
        assert!(
            store.get_checked(&code, &contract, &proof).is_err(),
            "get_checked() must reject stored certificate whose equivalence differs from fresh TCB cert"
        );

        // 2. Corrupt playbook.json must fail closed without silently overwriting disk contents
        let pb_path = tmp.join("playbook.json");
        let corrupt_bytes = b"{not valid json!!!";
        fs::write(&pb_path, corrupt_bytes).unwrap();
        let entry = PlaybookEntry {
            cache_key: fresh_cert.cache_key.clone(),
            kernel_name: "k".into(),
            family: "saxpy".into(),
            host_arch: "x86_64".into(),
            abi: "win64".into(),
            required_features: vec![],
            workload_size: 1024,
            verified_ns: 10.0,
            speedup_vs_sse2: 2.0,
            speedup_vs_avx2: 1.5,
            speedup_vs_avx512: 1.0,
            kasm_text: String::new(),
        };
        assert!(
            store.record_playbook(entry).is_err(),
            "record_playbook must propagate error on corrupt playbook.json"
        );
        assert_eq!(
            fs::read(&pb_path).unwrap(),
            corrupt_bytes,
            "record_playbook must NOT wipe corrupt playbook.json"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cache_key_bounded_read_roundtrip_and_playbook_security_invariants() {
        // 1. Cache key validation rejects traversal, uppercase, short/long, and non-hex
        let valid_key = "a".repeat(64);
        assert!(is_valid_cache_key(&valid_key));
        assert!(!is_valid_cache_key(&"a".repeat(63)));
        assert!(!is_valid_cache_key(&"a".repeat(65)));
        assert!(!is_valid_cache_key(&"A".repeat(64)));
        assert!(!is_valid_cache_key(&format!("../{}", "a".repeat(61))));
        assert!(!is_valid_cache_key(&format!("{}g", "a".repeat(63))));

        let tmp = std::env::temp_dir().join(format!("kproof_store_sec_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = VerifiedStore::open(&tmp).expect("open store");
        assert!(store.try_entry_path("../evil").is_err());
        assert!(store.try_entry_path(&valid_key).is_ok());

        // 2. Bounded regular-file reader: NotFound -> Ok(None), exact cap -> Ok(Some), cap+1 -> Err
        let missing = tmp.join("does_not_exist.json");
        assert_eq!(read_bounded_regular_file(&missing, 32).unwrap(), None);
        let small = tmp.join("small.bin");
        fs::write(&small, vec![42u8; 32]).unwrap();
        assert_eq!(read_bounded_regular_file(&small, 32).unwrap().unwrap().len(), 32);
        assert!(read_bounded_regular_file(&small, 31).is_err());
        #[cfg(unix)]
        {
            let link = tmp.join("link.bin");
            std::os::unix::fs::symlink(&small, &link).unwrap();
            assert!(
                read_bounded_regular_file(&link, 64).is_err(),
                "O_NOFOLLOW must reject symlink reads"
            );
        }

        // 3. Valid put -> get_checked -> verify_or_load cache hit, plus per-field cert tamper rejection
        let code = vec![0x31, 0xC0, 0xC3]; // xor eax, eax; ret
        let contract = Contract {
            name: "valid_zero_rt".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let proof = ProofMap::default();
        let fresh_cert = kproof_verify::verify(&code, &contract, &proof).expect("verify");
        let artifact = CandidateArtifact::from_bytes(contract.clone(), &code, proof.clone());

        // Reject tampered certificate fields in cert_matches_verified
        let mut bad = fresh_cert.clone();
        bad.code_sha256 = "0".repeat(64);
        assert!(!cert_matches_verified(&bad, &fresh_cert));
        let mut bad2 = fresh_cert.clone();
        bad2.contract_sha256 = "0".repeat(64);
        assert!(!cert_matches_verified(&bad2, &fresh_cert));
        let mut bad3 = fresh_cert.clone();
        bad3.proof_sha256 = "0".repeat(64);
        assert!(!cert_matches_verified(&bad3, &fresh_cert));
        let mut bad4 = fresh_cert.clone();
        bad4.policy_version = "kproof-policy-v0.0.0".into();
        assert!(!cert_matches_verified(&bad4, &fresh_cert));
        assert!(cert_matches_verified(&fresh_cert, &fresh_cert));

        store.put(&artifact, &fresh_cert).expect("put valid");
        let got = store.get_checked(&code, &contract, &proof).expect("get_checked").expect("hit");
        assert_eq!(got.certificate.cache_key, fresh_cert.cache_key);
        let outcome = store.verify_or_load(&code, &contract, &proof).expect("verify_or_load");
        assert!(outcome.cache_hit);

        // 4. Playbook record -> update -> load -> top_playbook ordering & invalid entry rejection
        let mk_entry = |key: String, name: &str, ns: f64| PlaybookEntry {
            cache_key: key,
            kernel_name: name.into(),
            family: "saxpy".into(),
            host_arch: "x86_64".into(),
            abi: "sysv64".into(),
            required_features: vec!["avx2".into()],
            workload_size: 4096,
            verified_ns: ns,
            speedup_vs_sse2: 2.0,
            speedup_vs_avx2: 1.5,
            speedup_vs_avx512: 1.0,
            kasm_text: String::new(),
        };
        let key_b = "b".repeat(64);
        assert!(store.record_playbook(mk_entry(fresh_cert.cache_key.clone(), "nan_bad", f64::NAN)).is_err());
        assert!(store.record_playbook(mk_entry(fresh_cert.cache_key.clone(), "neg_bad", -1.0)).is_err());
        assert_eq!(store.record_playbook(mk_entry(fresh_cert.cache_key.clone(), "slow_k", 100.0)).unwrap(), 1);
        // Faster entry takes rank 1; updating slow_k (50ns > 25ns) keeps it at rank 2 and total count at 2
        assert_eq!(store.record_playbook(mk_entry(key_b, "fast_k", 25.0)).unwrap(), 1);
        assert_eq!(store.record_playbook(mk_entry(fresh_cert.cache_key.clone(), "slow_k", 50.0)).unwrap(), 2);
        assert_eq!(store.load_playbook().len(), 2);
        let top = store.top_playbook(Some("saxpy"), 1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].kernel_name, "fast_k");

        // M2: Concurrent multi-thread playbook recording must preserve every distinct key without lost updates
        let tmp_arc = std::sync::Arc::new(tmp.clone());
        let mut joins = Vec::new();
        for t in 0..8usize {
            let root_t = std::sync::Arc::clone(&tmp_arc);
            joins.push(std::thread::spawn(move || {
                let s = VerifiedStore::open(&*root_t).unwrap();
                let mut key = format!("{:02x}", t);
                while key.len() < 64 {
                    key.push('0');
                }
                let e = PlaybookEntry {
                    cache_key: key,
                    kernel_name: format!("mt_{t}"),
                    family: "mt".into(),
                    host_arch: "x86_64".into(),
                    abi: "sysv64".into(),
                    required_features: vec!["avx2".into()],
                    workload_size: 1024,
                    verified_ns: 10.0 + t as f64,
                    speedup_vs_sse2: 2.0,
                    speedup_vs_avx2: 1.5,
                    speedup_vs_avx512: 1.0,
                    kasm_text: String::new(),
                };
                s.record_playbook(e).unwrap();
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        assert_eq!(store.load_playbook().len(), 10, "M2: all 2 + 8 concurrent playbook entries must survive");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn arch_forward_compat_and_unknown_feature_fail_closed() {
        use kproof_spec::{Arch, CpuFeature};
        let c = Contract {
            name: "arch_wire".into(),
            abi: Abi::SysV64,
            required_features: vec![CpuFeature::Avx2],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        let art = CandidateArtifact::from_bytes(c, &[0xC3], ProofMap::default());
        let mut val: serde_json::Value = serde_json::to_value(&art).unwrap();
        assert_eq!(val["arch"], "x86_64");
        // Legacy artifact without `"arch"` defaults cleanly to X86_64
        val.as_object_mut().unwrap().remove("arch");
        let legacy: CandidateArtifact = serde_json::from_value(val.clone()).unwrap();
        assert_eq!(legacy.arch, Arch::X86_64);
        // Native AArch64 architecture deserializes cleanly
        val["arch"] = serde_json::Value::String("aarch64".into());
        let a64: CandidateArtifact = serde_json::from_value(val.clone()).unwrap();
        assert_eq!(a64.arch, Arch::Aarch64);
        // Unknown future architecture fails closed
        val["arch"] = serde_json::Value::String("riscv64".into());
        assert!(serde_json::from_value::<CandidateArtifact>(val).is_err());
        // Unknown future CpuFeature fails closed
        assert!(serde_json::from_str::<CpuFeature>("\"Avx10_2\"").is_err());
    }

    #[test]
    fn multi_process_playbook_lock_and_cache_storm() {
        // Child worker entrypoint: contends directly on the OS-level `playbook.lock` & cache dir
        // WITHOUT sharing `PLAYBOOK_LOCK` in-process mutex!
        if let (Ok(dir), Ok(wid_s)) = (
            std::env::var("KPROOF_STORE_MP_WORKER_DIR"),
            std::env::var("KPROOF_STORE_MP_WORKER_ID"),
        ) {
            let wid: usize = wid_s.parse().unwrap();
            let store = VerifiedStore::open(&dir).expect("child open store");
            let code = vec![0x31, 0xC0, 0xC3];
            let contract = Contract {
                name: format!("mp_k_{wid}"),
                abi: Abi::host(),
                required_features: vec![],
                fp_policy: FpPolicy::ExactBits,
                params: vec![],
                regions: vec![],
                returns: ReturnDecl::Scalar { bits: 64 },
                max_bytes: 64,
            };
            let _ = store
                .verify_or_load(&code, &contract, &ProofMap::default())
                .expect("child verify_or_load");
            for j in 0..4usize {
                let key = sha256_bytes(format!("mp_entry_{wid}_{j}").as_bytes());
                let entry = PlaybookEntry {
                    cache_key: key,
                    kernel_name: format!("mp_{wid}_{j}"),
                    family: "mp_storm".into(),
                    host_arch: "x86_64".into(),
                    abi: if wid % 2 == 0 { "sysv64" } else { "win64" }.into(),
                    required_features: vec!["avx2".into()],
                    workload_size: 4096,
                    verified_ns: 10.0 + (wid * 10 + j) as f64,
                    speedup_vs_sse2: 2.0,
                    speedup_vs_avx2: 1.5,
                    speedup_vs_avx512: 1.0,
                    kasm_text: String::new(),
                };
                store.record_playbook(entry).expect("child record_playbook");
            }
            return;
        }

        // Parent coordinator: spawn 8 independent OS child processes pounding the same cache dir.
        let tmp = std::env::temp_dir().join(format!("kproof_store_mp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = VerifiedStore::open(&tmp).expect("parent open store");
        let exe = std::env::current_exe().expect("current_exe");
        let mut children = Vec::new();
        for wid in 0..8usize {
            let child = std::process::Command::new(&exe)
                .arg("--exact")
                .arg("tests::multi_process_playbook_lock_and_cache_storm")
                .env("KPROOF_STORE_MP_WORKER_DIR", &tmp)
                .env("KPROOF_STORE_MP_WORKER_ID", wid.to_string())
                .spawn()
                .expect("spawn child store worker");
            children.push(child);
        }
        for mut ch in children {
            let st = ch.wait().expect("wait child");
            assert!(st.success(), "child store worker failed with {st:?}");
        }
        let all = store.load_playbook();
        assert_eq!(all.len(), 32, "all 8 processes * 4 entries must survive without lost updates");
        assert!(
            !tmp.join("playbook.lock").exists(),
            "playbook.lock must be cleanly released after multi-process storm"
        );
        // Verify host-aware filtering returns only matching ABI/features
        let sysv_only = store.top_playbook_for_host(
            Some("mp_storm"),
            "x86_64",
            "sysv64",
            &["avx2".into()],
            100,
        );
        assert_eq!(sysv_only.len(), 16);
        let no_avx2 = store.top_playbook_for_host(Some("mp_storm"), "x86_64", "sysv64", &[], 100);
        assert!(no_avx2.is_empty());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn crash_truncated_json_invalid_keys_and_os_junction_fifo_rejection() {
        let tmp = std::env::temp_dir().join(format!("kproof_store_torture_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = VerifiedStore::open(&tmp).expect("open store");

        // 1. Reject non-64-hex cache_key & negative speedup in record_playbook
        let bad_key_entry = PlaybookEntry {
            cache_key: "../escape".into(),
            kernel_name: "k".into(),
            family: "f".into(),
            host_arch: "x86_64".into(),
            abi: "sysv64".into(),
            required_features: vec![],
            workload_size: 64,
            verified_ns: 1.0,
            speedup_vs_sse2: 1.0,
            speedup_vs_avx2: 1.0,
            speedup_vs_avx512: 1.0,
            kasm_text: String::new(),
        };
        assert!(store.record_playbook(bad_key_entry).is_err());

        let neg_speedup = PlaybookEntry {
            cache_key: "a".repeat(64),
            kernel_name: "k".into(),
            family: "f".into(),
            host_arch: "x86_64".into(),
            abi: "sysv64".into(),
            required_features: vec![],
            workload_size: 64,
            verified_ns: 1.0,
            speedup_vs_sse2: -0.5,
            speedup_vs_avx2: 1.0,
            speedup_vs_avx512: 1.0,
            kasm_text: String::new(),
        };
        assert!(store.record_playbook(neg_speedup).is_err());

        // 2. Crash-truncated cached module JSON fails cleanly with CacheIntegrityError
        let code = vec![0x31, 0xC0, 0xC3];
        let contract = Contract {
            name: "trunc_test".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let proof = ProofMap::default();
        store.verify_or_load(&code, &contract, &proof).unwrap();
        let key = composite_cache_key(&code, &contract, &proof);
        let entry_path = store.try_entry_path(&key).unwrap();
        let full = fs::read(&entry_path).unwrap();
        fs::write(&entry_path, &full[..full.len() / 2]).unwrap();
        assert_eq!(
            store.get_checked(&code, &contract, &proof).unwrap_err().code,
            DiagCode::CacheIntegrityError
        );

        // 3. 0-byte crash-truncated playbook.json must fail closed in record_playbook (no wipe)
        let pb = store.playbook_path();
        fs::write(&pb, b"").unwrap();
        assert!(store.load_playbook().is_empty());
        let good_entry = PlaybookEntry {
            cache_key: "c".repeat(64),
            kernel_name: "k".into(),
            family: "f".into(),
            host_arch: "x86_64".into(),
            abi: "sysv64".into(),
            required_features: vec![],
            workload_size: 64,
            verified_ns: 1.0,
            speedup_vs_sse2: 1.0,
            speedup_vs_avx2: 1.0,
            speedup_vs_avx512: 1.0,
            kasm_text: String::new(),
        };
        assert_eq!(
            store.record_playbook(good_entry).unwrap_err().code,
            DiagCode::CacheIntegrityError
        );

        // 4. Windows NTFS directory junction rejection (`mklink /J`)
        #[cfg(windows)]
        {
            let target_dir = tmp.join("real_target");
            let junction_dir = tmp.join("ntfs_junction");
            fs::create_dir_all(&target_dir).unwrap();
            let status = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    junction_dir.to_str().unwrap(),
                    target_dir.to_str().unwrap(),
                ])
                .status()
                .expect("run mklink /J");
            assert!(status.success(), "mklink /J should succeed without elevation");
            let err = VerifiedStore::open(&junction_dir)
                .err()
                .expect("NTFS junction cache root MUST be rejected");
            assert_eq!(err.code, DiagCode::CacheIntegrityError);
            let _ = fs::remove_dir(&junction_dir);
        }

        // 5. Unix symlink cache root + FIFO non-blocking rejection + 0600 file permissions
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let sym_root = tmp.join("sym_root");
            let real_dir = tmp.join("real_root");
            fs::create_dir_all(&real_dir).unwrap();
            std::os::unix::fs::symlink(&real_dir, &sym_root).unwrap();
            assert_eq!(
                VerifiedStore::open(&sym_root).err().unwrap().code,
                DiagCode::CacheIntegrityError
            );
            let fifo = tmp.join("evil.fifo");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo");
            if status.success() {
                assert_eq!(
                    read_bounded_regular_file(&fifo, 64).unwrap_err().code,
                    DiagCode::CacheIntegrityError
                );
            }
            // Verify cached module file mode is owner-only (0600)
            let store2 = VerifiedStore::open(&real_dir).unwrap();
            store2.verify_or_load(&code, &contract, &proof).unwrap();
            let p2 = store2.try_entry_path(&key).unwrap();
            let mode = fs::metadata(&p2).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "cache file must be mode 0600 on Unix");
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
