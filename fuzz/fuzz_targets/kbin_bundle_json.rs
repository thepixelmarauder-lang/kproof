#![no_main]

use kproof_ffi::{
    kproof_export_bundle_json, kproof_kernel_static_profile, kproof_register_bundle_str,
    kproof_register_kproof_str, kproof_registry_free, kproof_registry_new,
};
use kproof_spec::sha256_bytes;
use libfuzzer_sys::fuzz_target;
use std::ffi::{CStr, CString};
use std::sync::OnceLock;

fn seed_bundles() -> &'static [Vec<u8>] {
    static SEEDS: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    SEEDS.get_or_init(|| {
        let sources = [
            "kernel seed_scale(x: f32[n], out: mut f32[n], n: len, a: f32) {\n\
                for i in 0..n { out[i] = x[i] * a + 1.0; }\n\
            }\n",
            "kernel seed_f64_u8(v: u8[n], x: f64[n], out: mut f64[n], n: len) {\n\
                for i in 0..n { out[i] = select(v[i] != 0, x[i] * 2.0, 0.0); }\n\
            }\n",
            "kernel seed_compact(x: f32[n], out: mut f32[n], n: len, t: f32) -> u64 {\n\
                for i in 0..n { emit_if(x[i] > t, out, x[i]); }\n\
            }\n",
            "kernel seed_2d(src: f32[rows, cols], dst: mut f32[rows, cols], rows: len, cols: len) {\n\
                for_rows r in 0..rows { for c in 0..cols { dst[r, c] = src[r, c] + 1.0; } }\n\
            }\n",
        ];
        let mut out = Vec::new();
        unsafe {
            for (idx, src_str) in sources.iter().enumerate() {
                let reg = kproof_registry_new();
                assert!(!reg.is_null());
                let name = CString::new(format!("seed_{idx}")).unwrap();
                let src = CString::new(*src_str).unwrap();
                if kproof_register_kproof_str(reg, name.as_ptr(), src.as_ptr()) == 0 {
                    let raw = kproof_export_bundle_json(reg, name.as_ptr());
                    if !raw.is_null() {
                        out.push(CStr::from_ptr(raw).to_bytes().to_vec());
                    }
                }
                kproof_registry_free(reg);
            }
        }
        out
    })
}

// Coverage-guided FFI fuzzer for portable `.kbin` JSON bundle deserialization, `SdkMeta` validation,
// `sdk_meta_sha256` & certificate SHA-256 verification, and 512 KiB size-cap enforcement.
//
// Selector `data[0] % 3`:
//   0 => raw arbitrary JSON input up to 600 KiB (exercises parser & 512 KiB DoS boundary rejection)
//   1 => structure-aware byte mutation on a multi-seed `.kbin` corpus
//   2 => hash-recomputing structured `SdkMeta` mutator (mutates SdkMeta fields AND recomputes
//        `sdk_meta_sha256` to reach deep `validate_sdk_meta` checks past the SHA-256 gate!)
fuzz_target!(|data: &[u8]| {
    if data.len() < 3 || data.len() > 600_000 {
        return;
    }
    let seeds = seed_bundles();
    if seeds.is_empty() {
        return;
    }
    let mode = data[0] % 3;
    let seed = &seeds[(data[1] as usize) % seeds.len()];

    let payload_owned: Vec<u8>;
    let payload: &[u8] = match mode {
        0 => {
            let raw = &data[2..];
            if raw.contains(&0) {
                return;
            }
            raw
        }
        1 => {
            let mut buf = seed.clone();
            let mut i = 2usize;
            let mut edits = 0usize;
            while i + 2 < data.len() && edits < 8 {
                let pos = (u16::from_le_bytes([data[i], data[i + 1]]) as usize) % buf.len();
                let val = data[i + 2];
                if val != 0 {
                    buf[pos] = val;
                }
                i += 3;
                edits += 1;
            }
            payload_owned = buf;
            &payload_owned
        }
        _ => {
            let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(seed) else {
                return;
            };
            if let Some(meta) = val.get_mut("sdk_meta").and_then(|m| m.as_object_mut()) {
                let sel = data[2];
                if (sel & 1) != 0 {
                    meta.insert("streaming".into(), serde_json::json!((sel & 2) != 0));
                }
                if (sel & 4) != 0 {
                    meta.insert(
                        "full_overwrite_outputs".into(),
                        serde_json::json!((sel & 8) != 0),
                    );
                }
                if (sel & 16) != 0 {
                    let bad_name = String::from_utf8_lossy(&data[3..data.len().min(35)]).into_owned();
                    meta.insert(
                        "auto_parallel_void_param".into(),
                        serde_json::Value::String(bad_name),
                    );
                }
                if (sel & 32) != 0 {
                    meta.insert("reduce_op".into(), serde_json::json!((sel as u64) & 0x7));
                }
            }
            // Optionally recompute `sdk_meta_sha256` (so fuzz runs bypass the hash check and hammer `validate_sdk_meta`!)
            if (data[2] & 64) == 0 {
                if let Some(meta_val) = val.get("sdk_meta") {
                    if let Ok(meta_bytes) = serde_json::to_vec(meta_val) {
                        val["sdk_meta_sha256"] = serde_json::Value::String(sha256_bytes(&meta_bytes));
                    }
                }
            }
            payload_owned = val.to_string().into_bytes();
            &payload_owned
        }
    };

    let Ok(bundle_cs) = CString::new(payload) else {
        return;
    };
    let name_cs = CString::new("fuzz_bundle").unwrap();
    unsafe {
        let reg = kproof_registry_new();
        assert!(!reg.is_null());
        let rc = kproof_register_bundle_str(reg, name_cs.as_ptr(), bundle_cs.as_ptr());
        if rc == 0 {
            let _ = kproof_kernel_static_profile(reg, name_cs.as_ptr());
            let _ = kproof_export_bundle_json(reg, name_cs.as_ptr());
        }
        kproof_registry_free(reg);
    }
});
