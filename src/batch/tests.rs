//! Tiny synthetic decisions only (Issue #19). No game records, seeds or checkpoints.
use super::*;
use crate::discard::{Format, V1};
use crate::{check_fit, fit_batch, fit_batch_polish, score};
use std::{env, fs};

const LOCAL: &str = "D1 4 4,4,34,27,8 68,9,8,54,16";
const ZERO: &str = "0,0,0,0,0,0,0,0,0,0,0";

fn semantic(request: &str, columns: &[&str]) -> String {
    let legal = request.split_ascii_whitespace().nth(3).unwrap();
    let mut ids: Vec<u8> = legal.split(',').map(|v| v.parse().unwrap()).collect();
    ids.sort_unstable();
    let legal: Vec<_> = ids.iter().map(u8::to_string).collect();
    let mut fields = request.split_ascii_whitespace().collect::<Vec<_>>();
    let legal = legal.join(",");
    fields[0] = "D3";
    fields[3] = &legal;
    let cols: Vec<String> = ids
        .iter()
        .zip(columns)
        .map(|(id, c)| format!("{id}:{c}"))
        .collect();
    format!("{} {}", fields.join(" "), cols.join(" "))
}

fn zero_semantic(request: &str) -> String {
    let n = request
        .split_ascii_whitespace()
        .nth(3)
        .unwrap()
        .split(',')
        .count();
    semantic(request, &vec![ZERO; n])
}

/// The C3 form of a C2 request: one more column per candidate, in ID order.
fn tanyao(request: &str, extra: impl Fn(usize) -> &'static str) -> String {
    let mut fields: Vec<String> = request
        .split_ascii_whitespace()
        .map(str::to_string)
        .collect();
    fields[0] = "D4".to_string();
    for (i, f) in fields.iter_mut().skip(4).enumerate() {
        f.push(',');
        f.push_str(extra(i));
    }
    fields.join(" ")
}

/// A small, non-separable set: the same requests with several teachers.
fn rows(kind: Kind) -> Vec<String> {
    let requests = [
        LOCAL,
        "D1 27 8,9,10,11,26,27,28,29 16,18,20,22,52,55,56,58",
        "D1 27 4,27 55,8",
    ];
    let columns = [
        [
            "1,0,0,0.5,0,0,0.75,1,0,0,0.1",
            "0,0.5,0,0,1,0,0.25,0,1,0.5,0",
            "0.5,0,1,0,0,0.5,1,0,0,0,0",
            "0,0,0,1,0,1,0,1,1,0,0.2",
            "0,1,0.5,0,0,0,0.5,0,0,1,0",
        ]
        .as_slice(),
        [
            "0,0,0,0,0,0,1,1,0,0,0",
            "0.5,0.5,0,0,0,0,0.5,0,1,0,0.3",
            "0,1,0,0,0,0,0,1,0,1,0",
            "1,0,0,0.5,1,0,0.25,0,0,0,0.6",
            "0,0,1,0,0,1,0.75,1,1,0,0",
            "0,0,0,0,0,0,0,0,0,0,0",
            "0.5,0.25,0,1,0,0,1,0,0,0.25,0.1",
            "0,0,0.5,0,0,0.5,0,1,0,0,0",
        ]
        .as_slice(),
        ["0,0,0,1,0,0,0.5,0,1,0,0", "0.5,1,0,0,0,0,0,1,0,1,0.5"].as_slice(),
    ];
    let teachers: [&[u8]; 3] = [&[68, 9, 8, 16, 68, 54], &[18, 52, 20, 18, 56], &[55, 8, 55]];
    let mut out = Vec::new();
    for ((request, cols), labels) in requests.iter().zip(columns).zip(teachers) {
        for label in labels {
            let r = match kind {
                Kind::Local => format!("T1 {label} {request}"),
                Kind::Semantic => format!("T3 {label} {}", semantic(request, cols)),
                Kind::Tanyao => {
                    let c2 = semantic(request, cols);
                    let c3 = tanyao(&c2, |i| if i % 3 == 1 { "0.5" } else { "0" });
                    format!("T4 {label} {c3}")
                }
            };
            out.push(r);
        }
    }
    out
}

fn examples(kind: Kind, rows: &[String]) -> Vec<Example> {
    rows.iter().map(|r| example(kind, r).unwrap()).collect()
}

fn scores(model: &Model, kind: Kind, rows: &[String]) -> Vec<f64> {
    rows.iter()
        .flat_map(|r| {
            let request = r.splitn(3, ' ').nth(2).unwrap();
            let c = parse(kind, request).unwrap();
            c.iter()
                .map(|(_, x)| dot(&model.weights, x))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn local_candidates_are_the_v1_vectors() {
    let v1 = V1::parse(LOCAL).unwrap().describe();
    let batch: Vec<String> = parse(Kind::Local, LOCAL)
        .unwrap()
        .iter()
        .map(|(id, x)| {
            let x: Vec<_> = x.iter().map(f64::to_string).collect();
            format!("{id}:{}", x.join(","))
        })
        .collect();
    assert_eq!(v1, format!("F1 {}", batch.join(" ")));
}

#[test]
fn semantic_columns_follow_the_ids_exactly() {
    let row = semantic(
        LOCAL,
        &[
            "0.5,0,0,0,0,0,1,0,0,0,0",
            ZERO,
            ZERO,
            ZERO,
            "1,1,1,1,1,1,1,1,1,1,1",
        ],
    );
    let c = parse(Kind::Semantic, &row).unwrap();
    let local = parse(Kind::Local, LOCAL).unwrap();
    assert_eq!(c.len(), local.len());
    for ((id, x), (lid, lx)) in c.iter().zip(&local) {
        assert_eq!(id, lid);
        assert_eq!(&x[..8], lx.as_slice());
        assert_eq!(x.len(), 19);
    }
    assert_eq!(c[0].1[8], 0.5);
    assert_eq!(c[4].1[8..], [1.0; 11]);
    let base = zero_semantic(LOCAL);
    let good = parse(Kind::Semantic, &base).unwrap();
    assert_eq!(good.len(), 5);
    for bad in [
        base.replacen("D3", "D1", 1),
        base.replacen("8,9,16,54,68", "9,8,16,54,68", 1), // not ascending
        base.replacen("8,9,16,54,68", "08,9,16,54,68", 1), // not canonical
        base.replacen("8:", "9:", 1),                     // wrong ID
        base.rsplit_once(' ').unwrap().0.to_string(),     // missing field
        format!("{base} 70:{ZERO}"),                      // extra field
        base.replacen(ZERO, "0,0,0,0,0,0,0,0,0,0", 1),    // ten columns
        base.replacen(ZERO, "0,0,0,0,0,0,0,0,0,0,0,0", 1), // twelve
        base.replacen(ZERO, "NaN,0,0,0,0,0,0,0,0,0,0", 1),
        base.replacen(ZERO, "inf,0,0,0,0,0,0,0,0,0,0", 1),
        base.replacen(ZERO, "-0.5,0,0,0,0,0,0,0,0,0,0", 1),
        base.replacen(ZERO, "1.5,0,0,0,0,0,0,0,0,0,0", 1),
        base.replacen(ZERO, "x,0,0,0,0,0,0,0,0,0,0", 1),
        format!("T3 8 {base}"),
    ] {
        assert!(parse(Kind::Semantic, &bad).is_err(), "{bad}");
    }
    assert!(parse(Kind::Local, &base).is_err());
    assert!(parse(Kind::Semantic, LOCAL).is_err());
}

#[test]
fn c3_is_c2_plus_one_column_and_never_reads_c2_rows() {
    let c2 = zero_semantic(LOCAL);
    let c3 = tanyao(&c2, |i| if i == 2 { "0.5" } else { "0" });
    let a = parse(Kind::Semantic, &c2).unwrap();
    let b = parse(Kind::Tanyao, &c3).unwrap();
    for (i, ((id, x), (id3, x3))) in a.iter().zip(&b).enumerate() {
        assert_eq!((id, x3.len()), (id3, 20));
        assert_eq!(&x3[..19], x.as_slice());
        assert_eq!(x3[19], if i == 2 { 0.5 } else { 0.0 });
    }
    let two = tanyao(&c2, |_| "0,0");
    let high = tanyao(&c2, |_| "1.5");
    for (kind, bad) in [
        (Kind::Tanyao, c2.clone()),
        (Kind::Tanyao, c2.replacen("D3", "D4", 1)), // eleven columns
        (Kind::Tanyao, two),
        (Kind::Tanyao, high),
        (Kind::Semantic, c3.clone()),
        (Kind::Semantic, c3.replacen("D4", "D3", 1)), // twelve columns
        (Kind::Local, c3.clone()),
    ] {
        assert!(parse(kind, &bad).is_err(), "{kind:?} {bad}");
    }
    assert!(example(Kind::Tanyao, &format!("T4 68 {c3}")).is_ok());
    assert!(example(Kind::Tanyao, &format!("T3 68 {c3}")).is_err());
    assert!(example(Kind::Semantic, &format!("T3 68 {c3}")).is_err());
}

#[test]
fn a_zero_tanyao_column_nests_the_c2_fit() {
    let c2 = rows(Kind::Semantic);
    let zero: Vec<String> = c2
        .iter()
        .map(|r| {
            let (label, request) = r.strip_prefix("T3 ").unwrap().split_once(' ').unwrap();
            format!("T4 {label} {}", tanyao(request, |_| "0"))
        })
        .collect();
    let a = newton(
        &examples(Kind::Semantic, &c2),
        vec![0.0; 19],
        MAX_ITERATIONS,
    )
    .unwrap();
    let b = newton(
        &examples(Kind::Tanyao, &zero),
        vec![0.0; 20],
        MAX_ITERATIONS,
    )
    .unwrap();
    assert_eq!(b.weights[..19], a.weights[..]); // the same arithmetic, bit for bit
    assert_eq!(b.weights[19], 0.0);
}

#[test]
fn training_rows_need_the_exact_teacher_and_own_label() {
    let ok = format!("T3 68 {}", zero_semantic(LOCAL));
    assert!(example(Kind::Semantic, &ok).is_ok());
    for bad in [
        format!("T3 70 {}", zero_semantic(LOCAL)),
        format!("T3 068 {}", zero_semantic(LOCAL)),
        format!("T1 68 {}", zero_semantic(LOCAL)),
        format!("T3 68 {LOCAL}"),
    ] {
        assert!(example(Kind::Semantic, &bad).is_err(), "{bad}");
    }
    assert!(example(Kind::Local, &format!("T1 68 {LOCAL}")).is_ok());
    assert!(example(Kind::Local, &format!("T2 68 {LOCAL}")).is_err());
}

#[test]
fn newton_converges_with_the_regularised_optimum() {
    for kind in [Kind::Local, Kind::Semantic, Kind::Tanyao] {
        let data = examples(kind, &rows(kind));
        let fit = newton(&data, vec![0.0; kind.dims()], MAX_ITERATIONS).unwrap();
        assert!(fit.max_gradient <= TOLERANCE, "{kind:?}");
        assert!(fit.iterations > 0 && fit.iterations <= MAX_ITERATIONS);
        assert!(fit.objective.is_finite() && fit.objective > 0.0);
        // Stationary: the objective does not fall along any small coordinate move.
        let (f, _) = evaluate(&fit.weights, &data, None);
        for i in 0..kind.dims() {
            for eps in [1e-4, -1e-4] {
                let mut w = fit.weights.clone();
                w[i] += eps;
                assert!(evaluate(&w, &data, None).0 >= f - 1e-15);
            }
        }
    }
}

#[test]
fn row_order_and_start_do_not_change_the_fit_beyond_tolerance() {
    for kind in [Kind::Local, Kind::Semantic, Kind::Tanyao] {
        let forward = rows(kind);
        let mut backward = forward.clone();
        backward.reverse();
        let a = newton(
            &examples(kind, &forward),
            vec![0.0; kind.dims()],
            MAX_ITERATIONS,
        )
        .unwrap();
        let b = newton(
            &examples(kind, &backward),
            vec![0.0; kind.dims()],
            MAX_ITERATIONS,
        )
        .unwrap();
        let c = newton(
            &examples(kind, &forward),
            vec![0.5; kind.dims()],
            MAX_ITERATIONS,
        )
        .unwrap();
        let d = newton(
            &examples(kind, &forward),
            vec![0.0; kind.dims()],
            MAX_ITERATIONS,
        )
        .unwrap();
        assert_eq!(a.weights, d.weights); // the same input reproduces bit for bit
        for other in [&b, &c] {
            assert!((a.objective - other.objective).abs() <= 1e-12 * a.objective.abs());
            assert!(other.max_gradient <= TOLERANCE);
            // The objective is λ-strongly convex, so two stationary points within the
            // gradient tolerance differ by at most (‖g_a‖₂ + ‖g_b‖₂)/λ in weights. The
            // plan's fixed 1e-8 score check is implied only when that bound is below it.
            let data = examples(kind, &forward);
            let norm = |w: &[f64]| {
                evaluate(w, &data, None)
                    .1
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
            };
            let widest = data
                .iter()
                .flat_map(|e| e.x.iter())
                .map(|x| x.iter().map(|v| v * v).sum::<f64>().sqrt())
                .fold(0.0, f64::max);
            let weights = (norm(&a.weights) + norm(&other.weights)) / LAMBDA;
            let diff: f64 = a
                .weights
                .iter()
                .zip(&other.weights)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(diff <= weights + 1e-15);
            let ma = Model {
                kind,
                weights: a.weights.clone(),
            };
            let mo = Model {
                kind,
                weights: other.weights.clone(),
            };
            let bound = (weights * widest).max(1e-8);
            for (x, y) in scores(&ma, kind, &forward)
                .iter()
                .zip(scores(&mo, kind, &forward))
            {
                assert!((x - y).abs() <= bound);
            }
        }
    }
}

#[test]
fn zero_semantic_columns_nest_the_local_fit() {
    let local = rows(Kind::Local);
    let zero: Vec<String> = local
        .iter()
        .map(|r| {
            let (label, request) = r.strip_prefix("T1 ").unwrap().split_once(' ').unwrap();
            format!("T3 {label} {}", zero_semantic(request))
        })
        .collect();
    let a = newton(&examples(Kind::Local, &local), vec![0.0; 8], MAX_ITERATIONS).unwrap();
    let b = newton(
        &examples(Kind::Semantic, &zero),
        vec![0.0; 19],
        MAX_ITERATIONS,
    )
    .unwrap();
    assert_eq!(b.weights[8..], [0.0; 11]);
    let ma = Model {
        kind: Kind::Local,
        weights: a.weights.clone(),
    };
    let mb = Model {
        kind: Kind::Semantic,
        weights: b.weights.clone(),
    };
    for (x, y) in scores(&ma, Kind::Local, &local)
        .iter()
        .zip(scores(&mb, Kind::Semantic, &zero))
    {
        assert!((x - y).abs() <= 1e-8);
    }
    assert!((a.objective - b.objective).abs() <= 1e-12 * a.objective);
}

#[test]
fn failures_stop_without_rescue() {
    let data = examples(Kind::Local, &rows(Kind::Local));
    // Not converged within the allowed updates (checked after the last one too).
    assert!(newton(&data, vec![0.0; 8], 0).is_err());
    assert!(newton(&data, vec![0.0; 8], 1).is_err());
    assert!(newton(&[], vec![0.0; 8], MAX_ITERATIONS).is_err());
    assert!(newton(&data, vec![0.0; 19], MAX_ITERATIONS).is_err()); // dimension
    assert!(newton(&data, vec![f64::NAN; 8], MAX_ITERATIONS).is_err());
    // Armijo: ascent, non-finite and never-sufficient decrease all stop.
    assert!(armijo(1.0, 0.5, |_| 0.0).is_err());
    assert!(armijo(1.0, f64::NAN, |_| 0.0).is_err());
    assert!(armijo(f64::INFINITY, -1.0, |_| 0.0).is_err());
    assert!(armijo(1.0, -1.0, |_| f64::NAN).is_err());
    let mut calls = 0;
    assert!(
        armijo(1.0, -1.0, |_| {
            calls += 1;
            1.0
        })
        .is_err()
    );
    assert_eq!(calls, MAX_BACKTRACKS + 1);
    assert_eq!(
        armijo(1.0, -1.0, |t| if t > 0.3 { 2.0 } else { 0.0 }).unwrap(),
        (0.25, 2)
    );
    // Cholesky: indefinite or non-finite matrices stop.
    assert!(cholesky_solve(&[1.0, 2.0, 2.0, 1.0], &[1.0, 1.0]).is_err());
    assert!(cholesky_solve(&[f64::NAN, 0.0, 0.0, 1.0], &[1.0, 1.0]).is_err());
    assert_eq!(
        cholesky_solve(&[4.0, 2.0, 2.0, 3.0], &[2.0, 1.0]).unwrap(),
        vec![0.5, 0.0]
    );
}

#[test]
fn models_encode_exactly_and_reject_other_shapes() {
    let data = examples(Kind::Semantic, &rows(Kind::Semantic));
    let (model, _) = Model::fit(Kind::Semantic, &data).unwrap();
    let encoded = model.encode();
    assert!(encoded.starts_with("discard-batch-semantic-v1 "));
    assert_eq!(Model::decode(&encoded).unwrap().encode(), encoded);
    let local = format!("discard-batch-local-v1 {}", ["0"; 8].join(" "));
    assert_eq!(Model::decode(&local).unwrap().kind(), Kind::Local);
    for bad in [
        format!("discard-batch-local-v1 {}", ["0"; 9].join(" ")),
        format!("discard-batch-semantic-v1 {}", ["0"; 8].join(" ")),
        format!("discard-batch-semantic-v1 {}", ["0"; 20].join(" ")),
        format!("discard-batch-semantic-v2 {}", ["0"; 19].join(" ")),
        format!("discard-batch-semantic-v3 {}", ["0"; 20].join(" ")),
        format!("discard-linear-v1 {}", ["0"; 8].join(" ")),
        format!("discard-batch-local-v1 NaN {}", ["0"; 7].join(" ")),
        format!("discard-batch-local-v1 1e7 {}", ["0"; 7].join(" ")),
    ] {
        assert!(Model::decode(&bad).is_err(), "{bad}");
    }
}

#[test]
fn ties_go_to_the_lowest_action_id() {
    let model = Model::decode(&format!(
        "discard-batch-semantic-v1 {}",
        ["0"; 19].join(" ")
    ))
    .unwrap();
    let c = parse(Kind::Semantic, &zero_semantic(LOCAL)).unwrap();
    assert_eq!(model.predict(&c), "S1 8 8:0 9:0 16:0 54:0 68:0");
}

#[test]
fn cli_fit_writes_once_reports_and_scores_by_header() {
    for (kind, name) in [
        (Kind::Local, "local"),
        (Kind::Semantic, "semantic"),
        (Kind::Tanyao, "tanyao"),
    ] {
        let path = env::temp_dir().join(format!("lisjong-batch-{name}-{}.tmp", std::process::id()));
        let train = rows(kind)
            .iter()
            .map(|r| format!("{r}\n"))
            .collect::<String>();
        let n = rows(kind).len();
        let mut out = Vec::new();
        assert!(fit_batch(kind, train.as_bytes(), &path, n + 1, &mut out).is_err());
        assert!(fit_batch(kind, train.as_bytes(), &path, n - 1, &mut out).is_err());
        assert!(fit_batch(kind, &b""[..], &path, 0, &mut out).is_err());
        assert!(!path.exists() && out.is_empty());
        fit_batch(kind, train.as_bytes(), &path, n, &mut out).unwrap();
        let report = String::from_utf8(out).unwrap();
        assert!(report.starts_with("FIT1 iterations=") && report.ends_with('\n'));
        let header = fs::read_to_string(&path).unwrap();
        let mut again = Vec::new();
        assert!(fit_batch(kind, train.as_bytes(), &path, n, &mut again).is_err());
        assert_eq!(header, fs::read_to_string(&path).unwrap());
        fs::remove_file(&path).unwrap();
        // Score: the header picks the request version; labels and other versions stop.
        let request = rows(kind)[0].splitn(3, ' ').nth(2).unwrap().to_string();
        let mut output = Vec::new();
        score(format!("{header}{request}\n").as_bytes(), &mut output).unwrap();
        let model = Model::decode(&header).unwrap();
        let expected = model.predict(&parse(kind, &request).unwrap());
        assert_eq!(output, format!("READY1\n{expected}\n").as_bytes());
        for bad in [rows(kind)[0].clone(), LOCAL.replacen("D1", "D2", 1) + " -"] {
            assert!(score(format!("{header}{bad}\n").as_bytes(), &mut Vec::new()).is_err());
        }
    }
    // The v1 model keeps the v1 row limit and still refuses D3.
    let v1 = crate::discard::Model::<8>::default().encode();
    let d3 = zero_semantic(LOCAL);
    assert!(score(format!("{v1}\n{d3}\n").as_bytes(), &mut Vec::new()).is_err());
}

#[test]
fn semantic_rows_may_exceed_the_v1_limit_but_not_their_own() {
    let wide = "0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333,0.3333333333333333";
    let row = semantic(LOCAL, &[wide; 5]);
    assert!(row.len() > 1025);
    let header = format!("discard-batch-semantic-v1 {}", ["0"; 19].join(" "));
    let mut out = Vec::new();
    score(format!("{header}\n{row}\n").as_bytes(), &mut out).unwrap();
    let padded = format!("{row}{}", " ".repeat(16385));
    assert!(score(format!("{header}\n{padded}\n").as_bytes(), &mut Vec::new()).is_err());
}

// -- newton-polish-v1 (Issue #25) ------------------------------------------------------

/// Small sets drawn from `rows` with repetition, by a fixed generator.
fn drawn(kind: Kind, sets: usize) -> Vec<Vec<String>> {
    let pool = rows(kind);
    let mut state = 1u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    (0..sets)
        .map(|_| {
            (0..40 + next(60))
                .map(|_| pool[next(pool.len())].clone())
                .collect()
        })
        .collect()
}

#[test]
fn polish_changes_no_converged_fit_and_finishes_stalled_ones() {
    for kind in [Kind::Local, Kind::Semantic, Kind::Tanyao] {
        let zero = vec![0.0; kind.dims()];
        let mut stalled = 0;
        for set in drawn(kind, 200) {
            let data = examples(kind, &set);
            let plain = newton(&data, zero.clone(), MAX_ITERATIONS);
            let (fit, polished) = newton_polish(&data, zero.clone(), MAX_ITERATIONS).unwrap();
            assert!(fit.max_gradient <= TOLERANCE);
            match plain {
                Ok(old) => {
                    assert!(polished.is_none());
                    assert_eq!(
                        (old.weights, old.iterations, old.backtracks),
                        (fit.weights, fit.iterations, fit.backtracks)
                    );
                    assert_eq!(
                        (old.objective, old.max_gradient),
                        (fit.objective, fit.max_gradient)
                    );
                }
                Err(error) => {
                    stalled += 1;
                    let (reason, trace) = polished.as_ref().unwrap();
                    assert_eq!(error.to_string(), reason.message());
                    assert!((1..=MAX_POLISH).contains(&trace.predicted.len()));
                    assert_eq!(trace.gradients.len(), trace.predicted.len() + 1);
                    assert!(trace.gradients.windows(2).all(|g| g[1] < g[0]));
                    // An evaluation of its own, and the same result a second time.
                    let model = Model {
                        kind,
                        weights: fit.weights.clone(),
                    };
                    assert_eq!(
                        model.stationarity(&data).unwrap(),
                        (fit.objective, fit.max_gradient)
                    );
                    let (again, _) = newton_polish(&data, zero.clone(), MAX_ITERATIONS).unwrap();
                    assert_eq!(again.weights, fit.weights);
                    let line = record(&fit, polished.as_ref());
                    assert!(line.starts_with("FIT2 solver=newton-polish-v1 stalled="));
                }
            }
        }
        println!("{kind:?}: {stalled} stalled");
        assert!(stalled > 0, "{kind:?}: no stalled fit was exercised");
    }
}

#[test]
fn an_ordinary_iteration_limit_is_never_polished() {
    for kind in [Kind::Local, Kind::Semantic, Kind::Tanyao] {
        let data = examples(kind, &rows(kind));
        let zero = vec![0.0; kind.dims()];
        let needed = newton(&data, zero.clone(), MAX_ITERATIONS)
            .unwrap()
            .iterations;
        for limit in 0..needed {
            let error = newton_polish(&data, zero.clone(), limit)
                .unwrap_err()
                .to_string();
            assert!(
                error.starts_with(
                    "Newton did not converge; newton-polish-v1 refused: the iterations ran out"
                ),
                "{error}"
            );
        }
    }
}

#[test]
fn other_failures_are_never_polished() {
    let data = examples(Kind::Local, &rows(Kind::Local));
    for (data, init, message) in [
        (
            &[][..],
            vec![0.0; 8],
            "no rows or a row of another dimension",
        ),
        (
            &data,
            vec![0.0; 19],
            "no rows or a row of another dimension",
        ),
        (&data, vec![f64::NAN; 8], "non-finite objective or gradient"),
        (
            &data,
            vec![f64::INFINITY; 8],
            "non-finite objective or gradient",
        ),
    ] {
        let error = newton_polish(data, init, MAX_ITERATIONS).unwrap_err();
        assert_eq!(error.to_string(), message); // the original stop, nothing added
    }
    // Only a search whose every trial was finite counts as stalled.
    assert_eq!(armijo(1.0, 0.0, |_| 0.0), Err(Refused::Direction));
    assert_eq!(armijo(1.0, f64::NAN, |_| 0.0), Err(Refused::Direction));
    assert_eq!(
        armijo(1.0, -1.0, |_| 1.0),
        Err(Refused::Exhausted { finite: true })
    );
    assert_eq!(
        armijo(1.0, -1.0, |t| if t == 1.0 { f64::NAN } else { 1.0 }),
        Err(Refused::Exhausted { finite: false })
    );
}

#[test]
fn only_finite_searches_and_unbroken_runs_count_as_stalled() {
    let finite = Refused::Exhausted { finite: true };
    assert_eq!(finite.stalled(), Some(Stalled::LineSearch));
    for (refused, message) in [
        (Refused::Exhausted { finite: false }, "line search failed"),
        (Refused::Direction, "not a descent direction"),
    ] {
        assert_eq!((refused.stalled(), refused.message()), (None, message));
    }
    assert_eq!(crept(4, 1e-16, 2.0), 5);
    for predicted in [1e-12, 0.0, -1e-16, f64::NAN, f64::INFINITY] {
        assert_eq!(crept(4, predicted, 2.0), 0, "{predicted}");
    }
}

/// One-dimensional polish over scripted `(f, g, h)` values, one per evaluation.
fn scripted(
    reason: Stalled,
    start: f64,
    values: &[(f64, f64, f64)],
) -> (std::result::Result<Fit, &'static str>, usize) {
    let mut calls = 0;
    let stall = Stall {
        reason,
        weights: vec![start],
        iterations: 7,
        backtracks: 3,
    };
    let result = polish(
        |_, h| {
            let (f, g, hessian) = values[calls];
            calls += 1;
            h[0] = hessian;
            (f, vec![g])
        },
        &stall,
        &mut Trace::default(),
    );
    (result, calls)
}

#[test]
fn each_polish_condition_refuses() {
    let line = Stalled::LineSearch;
    let ok = (2.0, 2e-9, 1.0);
    let end = (2.0, 1e-10, 1.0);
    let (fit, calls) = scripted(line, 0.0, &[ok, end]);
    let fit = fit.unwrap();
    assert_eq!((fit.iterations, fit.backtracks, calls), (7, 3, 2));
    assert_eq!((fit.weights[0], fit.max_gradient), (-2e-9, 1e-10));

    let refused = |values: &[(f64, f64, f64)]| scripted(line, 0.0, values).0.unwrap_err();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [(bad, 2e-9, 1.0), (2.0, bad, 1.0), (2.0, 2e-9, bad)] {
            let what = "non-finite objective, gradient or Hessian";
            assert_eq!(refused(&[at]), what); // at the start
            assert_eq!(refused(&[ok, at]), what); // after an update
        }
        let (result, calls) = scripted(line, bad, &[ok, end]);
        assert_eq!((result.unwrap_err(), calls), ("weights out of range", 0));
    }
    // No positive definite Hessian, or a direction that is not finite.
    for h in [0.0, -1.0] {
        assert_eq!(refused(&[(2.0, 2e-9, h)]), "no finite Newton direction");
    }
    assert_eq!(
        refused(&[(2.0, 1e300, 1e-300)]),
        "no finite Newton direction"
    );
    // A predicted decrease that is zero, or that the objective could still show.
    let predicted = "the predicted decrease is not positive and below the rounding";
    assert_eq!(refused(&[(2.0, 0.0, 1.0)]), predicted);
    assert_eq!(refused(&[(2.0, 1e-200, 1.0)]), predicted); // underflows to zero
    assert_eq!(refused(&[(2.0, 1.5e-7, 1.0)]), predicted); // 2.25e-14 > 2e-14
    assert!(scripted(line, 0.0, &[(2.0, 1.4e-7, 1.0), end]).0.is_ok());
    assert_eq!(refused(&[(0.1, 1.1e-7, 1.0)]), predicted); // the scale is never below 1
    // A step out of the weight range.
    assert_eq!(
        scripted(line, 1e6, &[(2.0, -2e-9, 2.5e-4)]).0.unwrap_err(),
        "weights out of range"
    );
    let (result, calls) = scripted(line, 2e6, &[ok, end]);
    assert_eq!((result.unwrap_err(), calls), ("weights out of range", 0));
    // The gradient must shrink at every update.
    for g in [2e-9, 3e-9] {
        assert_eq!(refused(&[ok, (2.0, g, 1.0)]), "the gradient did not shrink");
    }
    // The objective may not rise over the start by more than its rounding, even if the
    // gradient has converged; slow rises add up.
    assert_eq!(
        refused(&[ok, (2.0 + 3e-13, 1e-10, 1.0)]),
        "the objective rose"
    );
    assert!(
        scripted(line, 0.0, &[ok, (2.0 + 1e-13, 1e-10, 1.0)])
            .0
            .is_ok()
    );
    assert_eq!(
        refused(&[ok, (2.0 + 1.5e-13, 1.9e-9, 1.0), (2.0 + 3e-13, 1e-10, 1.0)]),
        "the objective rose"
    );
    // Exactly five updates: the start and five evaluations, never a sixth.
    let slow: Vec<_> = (0..9)
        .map(|i| (2.0, 9e-9 - 1e-9 * f64::from(i), 1.0))
        .collect();
    let (result, calls) = scripted(line, 0.0, &slow);
    assert_eq!(
        (result.unwrap_err(), calls),
        (
            "not converged after the last allowed update",
            1 + MAX_POLISH
        )
    );
    let mut fifth = slow[..MAX_POLISH].to_vec();
    fifth.push(end);
    assert!(scripted(line, 0.0, &fifth).0.is_ok());
    // An iteration limit needs its run of steps below the rounding.
    let limit = |creep| scripted(Stalled::Iterations { creep }, 0.0, &[ok, end]);
    let (result, calls) = limit(MIN_CREEP - 1);
    assert_eq!(
        (result.unwrap_err(), calls),
        ("the iterations ran out without a stall", 0)
    );
    assert!(limit(MIN_CREEP).0.is_ok());
}

#[test]
fn cli_polish_is_opt_in_and_a_saved_model_can_be_checked() {
    let kind = Kind::Tanyao;
    let temp = |name: &str| {
        env::temp_dir().join(format!("lisjong-polish-{name}-{}.tmp", std::process::id()))
    };
    let (old, new) = (temp("old"), temp("new"));
    let n = rows(kind).len();
    let train = rows(kind)
        .iter()
        .map(|r| format!("{r}\n"))
        .collect::<String>();
    let (mut first, mut second) = (Vec::new(), Vec::new());
    fit_batch(kind, train.as_bytes(), &old, n, &mut first).unwrap();
    fit_batch_polish(kind, train.as_bytes(), &new, n, &mut second).unwrap();
    assert_eq!(fs::read(&old).unwrap(), fs::read(&new).unwrap());
    let first = String::from_utf8(first).unwrap();
    let second = String::from_utf8(second).unwrap();
    assert!(first.starts_with("FIT1 "));
    assert!(second.starts_with("FIT2 solver=newton-polish-v1 stalled=none "));
    assert!(second.contains(" updates=0 predicted=- gradients=- objectives=- "));
    let end = |s: &str| s[s.find("objective=").unwrap()..].to_string();
    assert!(second.ends_with(&end(&first)));
    // The check evaluates the saved weights on exactly the training rows.
    let model = fs::read_to_string(&new).unwrap();
    let mut out = Vec::new();
    check_fit(&model, train.as_bytes(), n, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        format!("CHECK1 {}", end(&first))
    );
    for (model, count) in [
        (model.clone(), n - 1),
        (model.clone(), n + 1),
        (model.replace("semantic-v2", "semantic-v1"), n),
        (model.replacen(' ', " NaN ", 1), n),
    ] {
        assert!(check_fit(&model, train.as_bytes(), count, &mut Vec::new()).is_err());
    }
    // Bad rows and an existing path leave nothing behind.
    let gone = temp("gone");
    let bad = fit_batch_polish(kind, &train.as_bytes()[1..], &gone, n, &mut Vec::new());
    assert!(bad.is_err() && !gone.exists());
    assert!(fit_batch_polish(kind, train.as_bytes(), &new, n, &mut Vec::new()).is_err());
    assert_eq!(fs::read_to_string(&new).unwrap(), model);
    for path in [old, new] {
        fs::remove_file(path).unwrap();
    }
}
