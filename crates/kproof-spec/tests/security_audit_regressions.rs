use kproof_spec::{
    Abi, Arch, CandidateArtifact, Contract, CtxFieldKind, DiagCode, Diagnostic, EquivalenceStatus,
    FpPolicy, ProofMap, ReturnDecl,
};

fn minimal_x86_contract() -> Contract {
    Contract {
        name: "spec_probe".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    }
}

#[test]
fn t3_rejects_unknown_duplicate_and_array_json_forms_on_custom_enums() {
    // Valid canonical internally-tagged forms MUST round-trip cleanly
    let fp_exact = serde_json::to_string(&FpPolicy::ExactBits).unwrap();
    assert_eq!(serde_json::from_str::<FpPolicy>(&fp_exact).unwrap(), FpPolicy::ExactBits);
    let fp_rel = serde_json::to_string(&FpPolicy::MaxRelErr { rel: 1e-4, abs: 1e-6 }).unwrap();
    assert_eq!(
        serde_json::from_str::<FpPolicy>(&fp_rel).unwrap(),
        FpPolicy::MaxRelErr { rel: 1e-4, abs: 1e-6 }
    );
    let ret_sc = serde_json::to_string(&ReturnDecl::Scalar { bits: 64 }).unwrap();
    assert_eq!(
        serde_json::from_str::<ReturnDecl>(&ret_sc).unwrap(),
        ReturnDecl::Scalar { bits: 64 }
    );
    let cfk_ptr = serde_json::to_string(&CtxFieldKind::Ptr { region: "a".into() }).unwrap();
    assert_eq!(
        serde_json::from_str::<CtxFieldKind>(&cfk_ptr).unwrap(),
        CtxFieldKind::Ptr { region: "a".into() }
    );
    let eq_dt = serde_json::to_string(&EquivalenceStatus::DiffTested { cases: 10, seed: 42 }).unwrap();
    assert_eq!(
        serde_json::from_str::<EquivalenceStatus>(&eq_dt).unwrap(),
        EquivalenceStatus::DiffTested { cases: 10, seed: 42 }
    );

    // T3: Unknown fields, duplicate keys, and JSON array forms MUST all fail closed!
    for bad_fp in [
        r#"{"mode":"ExactBits","extra":1}"#,
        r#"{"mode":"MaxRelErr","rel":0.001,"abs":0.001,"extra":1}"#,
        r#"{"mode":"MaxRelErr","rel":0.001,"rel":0.002,"abs":0.001}"#,
        r#"["MaxRelErr",0.001,0.001]"#,
        r#""ExactBits""#,
    ] {
        assert!(
            serde_json::from_str::<FpPolicy>(bad_fp).is_err(),
            "FpPolicy must reject malformed JSON: {bad_fp}"
        );
    }

    for bad_ret in [
        r#"{"kind":"Scalar","bits":64,"evil":true}"#,
        r#"{"kind":"Scalar","bits":64,"bits":32}"#,
        r#"["Scalar",64]"#,
        r#"{"kind":"Void","extra":1}"#,
    ] {
        assert!(
            serde_json::from_str::<ReturnDecl>(bad_ret).is_err(),
            "ReturnDecl must reject malformed JSON: {bad_ret}"
        );
    }

    for bad_cfk in [
        r#"{"kind":"Ptr","region":"a","extra":1}"#,
        r#"["Ptr","a"]"#,
        r#"{"kind":"Scalar64","min_u64":0,"max_u64":10,"extra":1}"#,
        r#"["Scalar64",0,10]"#,
        r#"{"kind":"Scalar64","min_u64":0,"min_u64":1,"max_u64":10}"#,
    ] {
        assert!(
            serde_json::from_str::<CtxFieldKind>(bad_cfk).is_err(),
            "CtxFieldKind must reject malformed JSON: {bad_cfk}"
        );
    }

    for bad_eq in [
        r#"{"status":"DiffTested","cases":4,"seed":1,"extra":9}"#,
        r#"["DiffTested",4,1]"#,
        r#"{"status":"DiffTested","cases":4,"cases":5,"seed":1}"#,
        r#"{"status":"Unchecked","extra":1}"#,
    ] {
        assert!(
            serde_json::from_str::<EquivalenceStatus>(bad_eq).is_err(),
            "EquivalenceStatus must reject malformed JSON: {bad_eq}"
        );
    }
}

#[test]
fn t8c_diagnostic_rejects_unknown_fields() {
    let orig = Diagnostic::simple(DiagCode::InvalidContract, "ok", None);
    let valid = serde_json::to_string(&orig).unwrap();
    let d: Diagnostic = serde_json::from_str(&valid).unwrap();
    assert_eq!(d.code, DiagCode::InvalidContract);

    let mut smuggled: serde_json::Value = serde_json::from_str(&valid).unwrap();
    smuggled["extra"] = serde_json::json!(1);
    assert!(
        serde_json::from_value::<Diagnostic>(smuggled).is_err(),
        "Diagnostic must reject unknown JSON fields"
    );
}

#[test]
fn t7_candidate_artifact_enforces_arch_matches_contract() {
    let contract = minimal_x86_contract();
    let mut art = CandidateArtifact::from_bytes(contract, &[0xC3], ProofMap::default());
    assert!(art.validate().is_ok());
    assert_eq!(art.decode_bytes().unwrap(), vec![0xC3]);

    // Flip arch to Aarch64 while contract ABI is SysV64 (x86-64) -> MUST fail closed!
    art.arch = Arch::Aarch64;
    let err_v = art.validate().unwrap_err();
    assert_eq!(err_v.code, DiagCode::InvalidContract);
    let err_d = art.decode_bytes().unwrap_err();
    assert_eq!(err_d.code, DiagCode::InvalidContract);
}
