//! Gun #7B — `kproof-store` Concurrent Cache Poisoning, Truncation, Symlink & FIFO Torture.
//!
//! Directly tests Claude's `L5` (cache poisoning) and `L9` (`O_NOFOLLOW` / symlink / FIFO special
//! files) plus concurrent multi-threaded `verify_or_load` / `get_checked` races under Rust ASan/TSan.

use kproof_spec::{composite_cache_key, Abi, Contract, DiagCode, FpPolicy, ProofMap, ReturnDecl};
use kproof_store::VerifiedStore;
use std::fs;
use std::sync::{Arc, Barrier};

fn trivial_x86_kernel() -> (Vec<u8>, Contract, ProofMap) {
    // xor eax, eax; ret
    let code = vec![0x31, 0xC0, 0xC3];
    let contract = Contract {
        name: "store_torture".into(),
        abi: Abi::host(),
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 64,
    };
    (code, contract, ProofMap::default())
}

#[test]
fn gun7_store_concurrent_races_corruption_and_tamper_rejection() {
    let tmp = std::env::temp_dir().join(format!("kp_store_torture_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let store = VerifiedStore::open(&tmp).expect("open store");
    let (code, contract, pm) = trivial_x86_kernel();
    let key = composite_cache_key(&code, &contract, &pm);
    let entry_path = store.entry_path(&key);

    // 1. Concurrent 8-thread verify_or_load storm on fresh cache
    let barrier = Arc::new(Barrier::new(8));
    let mut threads = Vec::new();
    for _ in 0..8 {
        let b = barrier.clone();
        let dir = tmp.clone();
        let cd = code.clone();
        let ct = contract.clone();
        let p = pm.clone();
        threads.push(std::thread::spawn(move || {
            let st = VerifiedStore::open(&dir).expect("open store in thread");
            b.wait();
            for _ in 0..15 {
                let out = st.verify_or_load(&cd, &ct, &p).expect("concurrent verify_or_load");
                assert_eq!(out.certificate.cache_key, composite_cache_key(&cd, &ct, &p));
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert!(entry_path.is_file());

    // 2. Single-byte corruption at 16 offsets -> MUST fail closed with CacheIntegrityError!
    let orig = fs::read(&entry_path).unwrap();
    for step in 0..16 {
        let mut bad = orig.clone();
        let pos = (step * orig.len()) / 16;
        bad[pos] ^= 0x55;
        fs::write(&entry_path, &bad).unwrap();
        let err = store.get_checked(&code, &contract, &pm).unwrap_err();
        assert_eq!(err.code, DiagCode::CacheIntegrityError, "byte flip at {pos} must reject");
    }

    // 3. Truncated JSON & junk file -> MUST fail closed with CacheIntegrityError!
    for junk in [b"".as_slice(), b"{".as_slice(), b"not json at all".as_slice(), &orig[..orig.len() / 2]] {
        fs::write(&entry_path, junk).unwrap();
        let err = store.get_checked(&code, &contract, &pm).unwrap_err();
        assert_eq!(err.code, DiagCode::CacheIntegrityError);
    }

    // 4. Path-traversal keys MUST never escape `store.root`!
    assert!(store.try_entry_path("../../etc/passwd").is_err());
    let escaped = store.entry_path("../../etc/passwd");
    assert!(escaped.starts_with(&tmp), "entry_path escaped root: {escaped:?}");

    // 5. Unix symlink (`O_NOFOLLOW`) and named pipe (`mkfifo` + `O_NONBLOCK`) MUST reject without hanging!
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::symlink;

        // 5a. Symlink planted at cache key
        let _ = fs::remove_file(&entry_path);
        symlink("/etc/passwd", &entry_path).expect("create symlink");
        let err_sym = store.get_checked(&code, &contract, &pm).unwrap_err();
        assert_eq!(err_sym.code, DiagCode::CacheIntegrityError, "symlink cache entry must reject");
        // Refusing to overwrite symlink on put/verify_or_load
        let err_put = store.verify_or_load(&code, &contract, &pm).unwrap_err();
        assert_eq!(err_put.code, DiagCode::CacheIntegrityError);
        let _ = fs::remove_file(&entry_path);

        // 5b. Symlink planted as cache root itself -> VerifiedStore::open MUST refuse!
        let sym_root = tmp.join("sym_root");
        symlink(&tmp, &sym_root).expect("symlink root");
        let err_root = match VerifiedStore::open(&sym_root) {
            Err(e) => e,
            Ok(_) => panic!("VerifiedStore::open must refuse symlink cache root"),
        };
        assert_eq!(err_root.code, DiagCode::CacheIntegrityError);
        let _ = fs::remove_file(&sym_root);

        // 5c. Named pipe (FIFO) planted at cache key -> MUST NOT hang (O_NONBLOCK + !is_file)!
        let c_fifo = CString::new(entry_path.as_os_str().as_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        let err_fifo = store.get_checked(&code, &contract, &pm).unwrap_err();
        assert_eq!(err_fifo.code, DiagCode::CacheIntegrityError, "FIFO cache entry must reject non-blocking");
        let _ = fs::remove_file(&entry_path);
    }

    let _ = fs::remove_dir_all(&tmp);
}
