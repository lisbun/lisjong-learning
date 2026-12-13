//! Tiny synthetic decisions only. No game records, match seeds or checkpoints.
use super::*;
use std::fs;

// The original v1 tests read unchanged against the v1 instances.
type Model = discard::Model<8>;
type Decision = discard::V1;
type ModelV2 = discard::Model<9>;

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

// ---- v2: v1 shape features + one riichi genbutsu flag (Issue #15) ----

const HAND_V2: &str = "D2 4 4,4,34,27,8 68,9,8,54,16";

fn predict_v2(model: &ModelV2, row: &str) -> String {
    model.predict(&V2::parse(row).unwrap())
}

fn v2_header(v1: &str, w9: &str) -> String {
    format!(
        "{} {w9}",
        v1.replacen("discard-linear-v1", "discard-linear-v2", 1)
    )
}

#[test]
fn v2_without_genbutsu_and_zero_weight_answers_exactly_as_v1() {
    for v1 in [
        "discard-linear-v1 0 0 10 20 1 0 0 0",
        "discard-linear-v1 0 0 0 0 0 1 10 100",
        "discard-linear-v1 -0.3 0.25 1e-3 -7 0.5 2 -1 3",
    ] {
        let old = Model::decode(v1).unwrap();
        let new = ModelV2::decode(&v2_header(v1, "0")).unwrap();
        for request in [HAND, "D1 27 8,9,10,11,26,27,28,29 16,18,20,22,52,55,56,58"] {
            let v2 = format!("{} -", request.replacen("D1", "D2", 1));
            assert_eq!(
                predict(&old, request),
                predict_v2(&new, &v2),
                "{v1} {request}"
            );
            // A safe kind that no candidate has changes nothing either.
            let v2 = format!("{} 33", request.replacen("D1", "D2", 1));
            assert_eq!(predict(&old, request), predict_v2(&new, &v2));
        }
    }
}

#[test]
fn genbutsu_flag_follows_the_base_kind_for_red_and_tsumogiri() {
    let model = ModelV2::decode("discard-linear-v2 0 0 0 0 0 0 0 0 1").unwrap();
    // 5m kind 4: ordinary 5m from hand (8), drawn 5m (9) and red 5m (68) share the flag.
    assert_eq!(
        predict_v2(&model, &format!("{HAND_V2} 4")),
        "S1 8 8:1 9:1 16:0 54:0 68:1"
    );
    assert_eq!(
        predict_v2(&model, &format!("{HAND_V2} 8,27")),
        "S1 16 8:0 9:0 16:1 54:1 68:0"
    );
    assert_eq!(
        predict_v2(&model, &format!("{HAND_V2} -")),
        "S1 8 8:0 9:0 16:0 54:0 68:0"
    );
    // The flag adds the weight to exactly the logit of v1 plus w9.
    let v1 = Model::decode("discard-linear-v1 0 0 10 20 1 0 0 0").unwrap();
    let v2 = ModelV2::decode("discard-linear-v2 0 0 10 20 1 0 0 0 0.5").unwrap();
    assert_eq!(predict(&v1, HAND), "S1 9 8:2 9:22 16:0 54:0 68:12");
    assert_eq!(
        predict_v2(&v2, &format!("{HAND_V2} 27")),
        "S1 9 8:2 9:22 16:0 54:0.5 68:12"
    );
}

#[test]
fn v2_rejects_malformed_safe_kinds_and_other_versions() {
    for safe in [
        "", "4,4", "8,4", "34", "36", "04", "+4", "4,", ",4", "-,4", "--", "x", "4 4",
    ] {
        let row = format!("{HAND_V2} {safe}");
        assert!(V2::parse(&row).is_err(), "{row:?}");
    }
    for row in [
        HAND.to_string(),
        HAND_V2.to_string(),
        format!("{HAND} -"),
        format!("{HAND_V2} - extra"),
        "D2 4 4,27 9,9 -".to_string(),
    ] {
        assert!(V2::parse(&row).is_err(), "{row}");
    }
    // v1 never reads a v2 request; v2 accepts the full kind range.
    assert!(Decision::parse(&format!("{HAND_V2} -")).is_err());
    assert!(V2::parse(&format!("{HAND_V2} 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33")).is_ok());
    let mut v2 = ModelV2::default();
    for row in [
        format!("T1 8 {HAND_V2} -"),
        format!("T2 8 {HAND}"),
        format!("T2 8 {HAND_V2}"),
        format!("T2 10 {HAND_V2} -"),
    ] {
        assert!(v2.update(&row).is_err(), "{row}");
    }
    let mut v1 = Model::default();
    assert!(v1.update(&format!("T2 8 {HAND_V2} -")).is_err());
    assert!(v1.update(&format!("T1 8 {HAND_V2} -")).is_err());
    for header in [
        "discard-linear-v1 0 0 0 0 0 0 0 0 0",
        "discard-linear-v2 0 0 0 0 0 0 0 0",
        "discard-linear-v2 0 0 0 0 0 0 0 0 0 0",
        "discard-linear-v2 0 0 0 0 0 0 0 0 NaN",
        "discard-linear-v2 0 0 0 0 0 0 0 0 1e7",
    ] {
        assert!(ModelV2::decode(header).is_err(), "{header}");
    }
}

#[test]
fn score_stream_accepts_only_its_models_request_version() {
    let v2 = format!("{}\n", ModelV2::default().encode());
    let v1 = format!("{}\n", Model::default().encode());
    for payload in [
        format!("{v2}{HAND}\n"),
        format!("{v1}{HAND_V2} -\n"),
        format!("{v2}T2 8 {HAND_V2} -\n"),
        format!("{v2}{HAND_V2} 4,4\n"),
    ] {
        let mut out = Vec::new();
        assert!(score(payload.as_bytes(), &mut out).is_err(), "{payload}");
        assert_eq!(out, b"READY1\n");
    }
    let mut out = Vec::new();
    score(format!("{v2}{HAND_V2} 4\n").as_bytes(), &mut out).unwrap();
    assert_eq!(out, b"READY1\nS1 8 8:0 9:0 16:0 54:0 68:0\n");
}

fn fit_bytes(v2: bool, rows: &str, n: usize) -> io::Result<String> {
    // Tests run in parallel threads of one process: one path per call.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = env::temp_dir().join(format!(
        "lisjong-synthetic-{}-fit-{call}.tmp",
        std::process::id()
    ));
    let result = if v2 {
        fit_v2(rows.as_bytes(), &path, n)
    } else {
        fit(rows.as_bytes(), &path, n)
    };
    let text = result.map(|()| fs::read_to_string(&path).unwrap());
    let _ = fs::remove_file(&path);
    text
}

const ROWS: [&str; 3] = [
    "68 D1 4 4,4,34,27,8 68,9,8,54,16",
    "16 D1 27 8,9,10,11,26,27,28,29 16,18,20,22,52,55,56,58",
    "16 D1 4 4,27,8,9,10 9,54,16,18,20",
];

fn rows(v2: bool, safe: &[&str]) -> String {
    ROWS.iter()
        .zip(safe)
        .map(|(row, s)| {
            if v2 {
                format!("T2 {} {s}\n", row.replacen("D1", "D2", 1))
            } else {
                format!("T1 {row}\n")
            }
        })
        .collect()
}

#[test]
fn v2_without_genbutsu_learns_v1_weights_bit_for_bit_and_zero_w9() {
    let v1 = fit_bytes(false, &rows(false, &["-"; 3]), 3).unwrap();
    let v2 = fit_bytes(true, &rows(true, &["-"; 3]), 3).unwrap();
    assert_eq!(v2_header(v1.trim_end(), "0") + "\n", v2);
    // A kind no candidate has: still no feature difference anywhere.
    let v2 = fit_bytes(true, &rows(true, &["33"; 3]), 3).unwrap();
    assert_eq!(v2_header(v1.trim_end(), "0") + "\n", v2);
}

#[test]
fn constant_flag_moves_no_choice_and_only_rounding_of_w9() {
    // Every candidate genbutsu: the gradient of w9 is zero up to rounding.
    let all = ["4,8,27", "8,9,10,11,26,27,28,29", "4,8,9,10,27"];
    let v1 = fit_bytes(false, &rows(false, &["-"; 3]), 3).unwrap();
    let v2 = fit_bytes(true, &rows(true, &all), 3).unwrap();
    let old = Model::decode(&v1).unwrap();
    let new = ModelV2::decode(&v2).unwrap();
    let w9: f64 = v2.split_ascii_whitespace().last().unwrap().parse().unwrap();
    assert!(w9.abs() < 1e-12, "{w9}");
    for (row, safe) in ROWS.iter().zip(all) {
        let request = row.split_once(' ').unwrap().1;
        let a = predict(&old, request);
        let b = predict_v2(&new, &format!("{} {safe}", request.replacen("D1", "D2", 1)));
        assert_eq!(a.split(' ').nth(1), b.split(' ').nth(1), "{request}");
    }
}

#[test]
fn varying_flag_learns_a_positive_weight_toward_genbutsu_teachers() {
    // The teacher always discards the only genbutsu candidate.
    let rows = "T2 16 D2 4 4,4,34,27,8 68,9,8,54,16 8\nT2 54 D2 4 4,4,34,27,8 68,9,8,54,16 27\n";
    let v2 = fit_bytes(true, rows, 2).unwrap();
    let w9: f64 = v2.split_ascii_whitespace().last().unwrap().parse().unwrap();
    assert!(w9 > 0.0, "{v2}");
    assert!(v2.starts_with("discard-linear-v2 "));
    // fit never accepts the other version's rows; fit-v2 never writes a v1 model.
    assert!(fit_bytes(false, rows, 2).is_err());
    assert!(fit_bytes(true, &format!("T1 {}\n", ROWS[0]), 1).is_err());
}

#[test]
fn features_are_the_scored_vectors_and_take_no_label_or_other_version() {
    let mut out = Vec::new();
    features(format!("{HAND}\n{HAND}\n").as_bytes(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], lines[1]);
    // 5m hand copy, 5m tsumogiri, 9m, East, red 5m: the red copy and the plain copy
    // differ only in the red flag; hand and tsumogiri only in the tsumogiri flag.
    assert_eq!(
        lines[0],
        "F1 8:0,0,0,0,2,0,0,0 9:0,0,0,1,2,0,0,0 16:0,1,0,0,0,0,0,0 \
         54:1,0,0,0,0,0,0,0 68:0,0,1,0,2,0,0,0"
    );
    // Logits are the dot products of these vectors with the weights.
    let weights = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -2.0, 3.0];
    let header = format!(
        "discard-linear-v1 {}",
        weights.map(|w| w.to_string()).join(" ")
    );
    let model = Model::decode(&header).unwrap();
    let scored = predict(&model, HAND);
    for (pair, logit) in lines[0].split(' ').skip(1).zip(scored.split(' ').skip(2)) {
        let (id, xs) = pair.split_once(':').unwrap();
        let (id2, value) = logit.split_once(':').unwrap();
        let dot: f64 = xs
            .split(',')
            .zip(weights)
            .map(|(x, w)| x.parse::<f64>().unwrap() * w)
            .sum();
        assert_eq!(id, id2);
        assert_eq!(dot, value.parse::<f64>().unwrap());
    }
    for bad in [
        format!("T1 9 {HAND}\n"),
        format!("{} -\n", HAND.replacen("D1", "D2", 1)),
        "D1 4 4,4 9\n".to_string(),
        HAND.to_string(), // no trailing newline
    ] {
        assert!(features(bad.as_bytes(), &mut Vec::new()).is_err(), "{bad}");
    }
    let mut empty = Vec::new();
    features(&b""[..], &mut empty).unwrap();
    assert!(empty.is_empty());
}
