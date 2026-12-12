//! Tiny synthetic decisions only. No game records, match seeds or checkpoints.
use super::*;
use std::fs;

const HAND: &str = "D1 4 4,4,34,27,8 68,9,8,54,16";

fn predict(model: &Model, row: &str) -> String {
    model.predict(&Decision::parse(row).unwrap())
}

#[test]
fn exact_actions_and_ties_are_independent_of_input_order() {
    let zero = Model::default();
    let expected = "S1 8 8:0 9:0 16:0 54:0 68:0";
    assert_eq!(predict(&zero, HAND), expected);
    assert_eq!(predict(&zero, "D1 4 8,27,4,34,4 8,16,54,68,9"), expected);
    assert_eq!(predict(&zero, "D1 4 4,4,34,27,8 54,16"), "S1 16 16:0 54:0");
}

#[test]
fn red_five_and_drawn_copy_are_distinct_but_share_shape() {
    let model = Model::decode("discard-linear-v1 0 0 10 20 1 0 0 0").unwrap();
    assert_eq!(predict(&model, HAND), "S1 9 8:2 9:22 16:0 54:0 68:12");
}

#[test]
fn shape_does_not_cross_suits_or_include_honor_runs() {
    let model = Model::decode("discard-linear-v1 0 0 0 0 0 1 10 100").unwrap();
    let row = "D1 27 8,9,10,11,26,27,28,29 16,18,20,22,52,55,56,58";
    assert_eq!(
        predict(&model, row),
        "S1 18 16:0 18:111 20:102 22:111 52:0 55:0 56:0 58:0"
    );
}

#[test]
fn update_uses_only_legal_candidates_and_the_exact_teacher() {
    let mut model = Model::default();
    let example = "D1 27 4,27 55,8";
    assert_eq!(predict(&model, example), "S1 8 8:0 55:0");
    model.update(&format!("T1 55 {example}")).unwrap();
    // Two equiprobable actions, rate .05, two active features for the teacher.
    assert_eq!(predict(&model, example), "S1 55 8:0 55:0.05");
    let before = model.encode();
    assert!(model.update(&format!("T1 54 {example}")).is_err());
    assert_eq!(before, model.encode());
    assert_eq!(Model::decode(&before).unwrap().encode(), before);
}

#[test]
fn rejects_malformed_or_ambiguous_inputs() {
    for row in [
        "D2 4 4,27 9,54",
        "D1 4 4,27 9,54 extra",
        "D1 4 4,27 9",
        "D1 4 4,27 9,9",
        "D1 4 4,27 8,54",
        "D1 4 4,27 9,55",
        "D1 4 4,27 9,68",
        "D1 4 34,27 68,54",
        "D1 4 4,37 9,74",
        "D1 4 4,4,4,4,34 8,9",
        "D1 4 4,34,34,27,8 8,68",
        "D1 4 4,27,8 9,54",
        "D1 4 4,27 9,254",
        "D1 4 4,27 9,54,9",
    ] {
        assert!(Decision::parse(row).is_err(), "{row}");
    }
    let mut model = Model::default();
    for row in ["T2 8 D1 4 4,27 9,54", "T1 9 D1 4 4,27 8,54", HAND] {
        assert!(model.update(row).is_err());
    }
    for header in [
        "discard-linear-v2 0 0 0 0 0 0 0 0",
        "discard-linear-v1 0 0 0 0 0 0 0",
        "discard-linear-v1 0 0 0 0 0 0 0 0 0",
        "discard-linear-v1 NaN 0 0 0 0 0 0 0",
        "discard-linear-v1 0 0 inf 0 0 0 0 0",
        "discard-linear-v1 1e308 0 0 0 0 0 0 0",
    ] {
        assert!(Model::decode(header).is_err());
    }
}

#[test]
fn stream_rejects_labels_unknown_models_and_oversized_rows() {
    let mut out = Vec::new();
    assert!(score(&b""[..], &mut out).is_err());
    assert!(score(&b"unknown\n"[..], &mut out).is_err());
    for bad in [
        format!("T1 9 {HAND}"),
        format!("{HAND}{}", " ".repeat(1025)),
    ] {
        let payload = format!("{}\n{bad}\n", Model::default().encode());
        assert!(score(payload.as_bytes(), &mut out).is_err());
    }
    assert_eq!(out, b"READY1\nREADY1\n");
}

#[test]
fn fit_save_reload_score_and_never_overwrite() {
    let path = env::temp_dir().join(format!("lisjong-synthetic-{}.tmp", std::process::id()));
    let train = format!("T1 68 {HAND}\n");
    assert!(fit(&b""[..], &path, 0).is_err());
    assert!(fit(format!("{train}bad\n").as_bytes(), &path, 2).is_err());
    assert!(fit(train.as_bytes(), &path, 2).is_err());
    assert!(fit(train.trim().as_bytes(), &path, 1).is_err());
    assert!(fit(train.repeat(2).as_bytes(), &path, 1).is_err());
    assert!(!path.exists());
    fit(train.as_bytes(), &path, 1).unwrap();
    let header = fs::read_to_string(&path).unwrap();
    assert!(fit(format!("T1 9 {HAND}\n").as_bytes(), &path, 1).is_err());
    assert_eq!(header, fs::read_to_string(&path).unwrap());
    fs::remove_file(path).unwrap();
    let mut output = Vec::new();
    let stream = format!("{header}{HAND}\n{HAND}\n");
    score(stream.as_bytes(), &mut output).unwrap();
    let expected = predict(&Model::decode(&header).unwrap(), HAND);
    assert!(expected.starts_with("S1 68 "));
    assert_eq!(
        output,
        format!("READY1\n{expected}\n{expected}\n").as_bytes()
    );
}
