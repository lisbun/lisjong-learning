//! Issue #19: one batch fit for the comparison models C0 and C2; Issue #25 adds C3.
//!
//! C0 reads the v1 `T1`/`D1` rows (the eight local-shape features, v1 arithmetic).
//! C2 reads `T3`/`D3` rows: the same eight plus eleven host-computed semantic columns,
//! one `id:c1,..,c11` field per legal action in ascending ID order. C3 (Issue #25) reads
//! `T4`/`D4` rows: the C2 fields with one more column, `tanyao_gap`. All minimise the
//! row-mean softmax cross-entropy plus (LAMBDA/2)|w|^2 from zero with damped Newton
//! steps: stable log-sum-exp, a Cholesky solve of the mean-NLL Hessian plus LAMBDA*I
//! (no inverse), Armijo backtracking. Any failure stops; nothing is rescued. The v1/v2
//! `fit`, `score`, requests and models are untouched.
//!
//! Issue #25 adds one explicit mode, `newton-polish-v1`: the same descent, and at most
//! `MAX_POLISH` further full Newton steps when it stopped on the rounding of the
//! objective. Objective, LAMBDA, start and TOLERANCE are the same, and a descent that
//! converges gives the same bytes in both modes.
use crate::discard::{invalid, list, shape_candidates};
use std::io;

type Result<T> = io::Result<T>;

pub(crate) const LAMBDA: f64 = 0.01;
pub(crate) const TOLERANCE: f64 = 1e-9;
pub(crate) const MAX_ITERATIONS: usize = 100;
pub(crate) const MAX_BACKTRACKS: usize = 30;
pub(crate) const ARMIJO: f64 = 1e-4;
pub(crate) const SEMANTIC_COLUMNS: usize = 11;
pub(crate) const TANYAO_COLUMNS: usize = SEMANTIC_COLUMNS + 1;
const MAX_WEIGHT: f64 = 1e6;
/// The opt-in mode of Issue #25. Its constants are part of this version.
pub(crate) const POLISH: &str = "newton-polish-v1";
/// A predicted decrease below this share of max(1, |f|) is lost in the rounding of f.
pub(crate) const RESOLUTION: f64 = 1e-14;
/// The objective may end this share of max(1, |f|) above the start of the polish. The
/// rounding of a sum grows with its rows, so this is wider than RESOLUTION; what bounds
/// the distance to the optimum is TOLERANCE on the gradient.
pub(crate) const MAX_RISE: f64 = 1e-13;
/// Weight updates after a stalled descent.
pub(crate) const MAX_POLISH: usize = 5;
/// A descent that used up its iterations counts as stalled only if at least this many
/// accepted steps in a row, its last ones, had a predicted decrease below the rounding.
pub(crate) const MIN_CREEP: usize = 5;

fn stop(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Local,
    Semantic,
    Tanyao,
}

impl Kind {
    pub(crate) const fn model(self) -> &'static str {
        match self {
            Self::Local => "discard-batch-local-v1",
            Self::Semantic => "discard-batch-semantic-v1",
            Self::Tanyao => "discard-batch-semantic-v2",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Local => "T1 ",
            Self::Semantic => "T3 ",
            Self::Tanyao => "T4 ",
        }
    }

    /// Host-computed columns per candidate, after the eight local-shape features.
    const fn columns(self) -> usize {
        match self {
            Self::Local => 0,
            Self::Semantic => SEMANTIC_COLUMNS,
            Self::Tanyao => TANYAO_COLUMNS,
        }
    }

    pub(crate) const fn dims(self) -> usize {
        8 + self.columns()
    }

    /// Longest accepted row, newline included. C0 keeps the v1 row limit.
    pub(crate) const fn max_row(self) -> u64 {
        match self {
            Self::Local => 1025,
            Self::Semantic | Self::Tanyao => 16385,
        }
    }

    pub(crate) fn of_model(header: &str) -> Option<Self> {
        match header.split_ascii_whitespace().next() {
            Some(h) if h == Self::Local.model() => Some(Self::Local),
            Some(h) if h == Self::Semantic.model() => Some(Self::Semantic),
            Some(h) if h == Self::Tanyao.model() => Some(Self::Tanyao),
            _ => None,
        }
    }
}

pub(crate) type Candidates = Vec<(u8, Vec<f64>)>;

fn unit(s: &str) -> Result<f64> {
    let v: f64 = s.parse().map_err(|_| invalid())?;
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(invalid())
    }
}

/// The candidates of one label-free request of the kind's own version.
pub(crate) fn parse(kind: Kind, row: &str) -> Result<Candidates> {
    let fields: Vec<_> = row.split_ascii_whitespace().collect();
    match (kind, fields.as_slice()) {
        (Kind::Local, ["D1", draw, hand, legal]) => Ok(shape_candidates(draw, hand, legal)?
            .into_iter()
            .map(|(id, x)| (id, x.to_vec()))
            .collect()),
        (Kind::Semantic, ["D3", draw, hand, legal, columns @ ..])
        | (Kind::Tanyao, ["D4", draw, hand, legal, columns @ ..]) => {
            // The host writes ascending canonical IDs and one column field per ID.
            let ids = list(legal)?;
            let canonical: Vec<_> = ids.iter().map(u8::to_string).collect();
            if ids.windows(2).any(|p| p[0] >= p[1]) || *legal != canonical.join(",") {
                return Err(invalid());
            }
            let shape = shape_candidates(draw, hand, legal)?;
            if columns.len() != shape.len() {
                return Err(invalid());
            }
            let mut out = Vec::with_capacity(shape.len());
            for ((id, x), field) in shape.into_iter().zip(columns) {
                let (name, values) = field.split_once(':').ok_or_else(invalid)?;
                if name != id.to_string() {
                    return Err(invalid());
                }
                let values = values.split(',').map(unit).collect::<Result<Vec<_>>>()?;
                if values.len() != kind.columns() {
                    return Err(invalid());
                }
                let mut v = x.to_vec();
                v.extend(values);
                out.push((id, v));
            }
            Ok(out)
        }
        _ => Err(invalid()),
    }
}

pub(crate) struct Example {
    x: Vec<Vec<f64>>,
    teacher: usize,
}

/// One training row: the teacher must be an exact candidate of the request.
pub(crate) fn example(kind: Kind, row: &str) -> Result<Example> {
    let (label, request) = row
        .strip_prefix(kind.label())
        .and_then(|r| r.split_once(' '))
        .ok_or_else(invalid)?;
    let teacher: u8 = label.parse().map_err(|_| invalid())?;
    if label != teacher.to_string() {
        return Err(invalid());
    }
    let candidates = parse(kind, request)?;
    let teacher = candidates
        .iter()
        .position(|(id, _)| *id == teacher)
        .ok_or_else(invalid)?;
    Ok(Example {
        x: candidates.into_iter().map(|(_, x)| x).collect(),
        teacher,
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Objective and gradient; with `hessian`, also the mean-NLL Hessian plus LAMBDA*I.
/// Rows in input order, candidates in ascending ID order: one canonical summation.
fn evaluate(w: &[f64], data: &[Example], mut hessian: Option<&mut [f64]>) -> (f64, Vec<f64>) {
    let n = w.len();
    let mut nll = 0.0;
    let mut g = vec![0.0; n];
    if let Some(h) = hessian.as_deref_mut() {
        h.fill(0.0);
    }
    for e in data {
        let s: Vec<f64> = e.x.iter().map(|x| dot(w, x)).collect();
        let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
        let z: f64 = exp.iter().sum();
        nll += top + z.ln() - s[e.teacher];
        let mut mu = vec![0.0; n];
        for (x, ex) in e.x.iter().zip(&exp) {
            let p = ex / z;
            for (m, xi) in mu.iter_mut().zip(x) {
                *m += p * xi;
            }
            if let Some(h) = hessian.as_deref_mut() {
                for i in 0..n {
                    for j in 0..n {
                        h[i * n + j] += p * x[i] * x[j];
                    }
                }
            }
        }
        for ((gi, m), t) in g.iter_mut().zip(&mu).zip(&e.x[e.teacher]) {
            *gi += m - t;
        }
        if let Some(h) = hessian.as_deref_mut() {
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] -= mu[i] * mu[j];
                }
            }
        }
    }
    let rows = data.len() as f64;
    let f = nll / rows + 0.5 * LAMBDA * dot(w, w);
    for (gi, wi) in g.iter_mut().zip(w) {
        *gi = *gi / rows + LAMBDA * wi;
    }
    if let Some(h) = hessian {
        for (i, v) in h.iter_mut().enumerate() {
            *v /= rows;
            if i % (n + 1) == 0 {
                *v += LAMBDA; // once
            }
        }
    }
    (f, g)
}

/// Solve `h x = b` by Cholesky. `h` must be symmetric positive definite.
pub(crate) fn cholesky_solve(h: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let n = b.len();
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let d = h[j * n + j] - (0..j).map(|k| l[j * n + k] * l[j * n + k]).sum::<f64>();
        if !(d.is_finite() && d > 0.0) {
            return Err(stop("Hessian factorization failed"));
        }
        l[j * n + j] = d.sqrt();
        for i in j + 1..n {
            let v = h[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = v / l[j * n + j];
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (b[i] - (0..i).map(|k| l[i * n + k] * y[k]).sum::<f64>()) / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|k| l[k * n + i] * x[k]).sum::<f64>()) / l[i * n + i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(stop("non-finite Newton direction"))
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Refused {
    /// The direction or the objective at the start is unusable.
    Direction,
    /// Every step length was tried; `finite` if every trial objective was finite.
    Exhausted { finite: bool },
}

impl Refused {
    /// Only a search whose every trial was finite is a stall.
    const fn stalled(&self) -> Option<Stalled> {
        match self {
            Self::Exhausted { finite: true } => Some(Stalled::LineSearch),
            Self::Exhausted { finite: false } | Self::Direction => None,
        }
    }

    const fn message(&self) -> &'static str {
        match self {
            Self::Exhausted { .. } => Stalled::LineSearch.message(),
            Self::Direction => "not a descent direction",
        }
    }
}

/// Armijo backtracking from step 1, halving at most MAX_BACKTRACKS times.
/// Returns the accepted step and the number of halvings.
pub(crate) fn armijo(
    f0: f64,
    slope: f64,
    mut f: impl FnMut(f64) -> f64,
) -> std::result::Result<(f64, usize), Refused> {
    if !(f0.is_finite() && slope.is_finite() && slope < 0.0) {
        return Err(Refused::Direction);
    }
    let mut t = 1.0;
    let mut finite = true;
    for k in 0..=MAX_BACKTRACKS {
        let v = f(t);
        if v.is_finite() && v <= f0 + ARMIJO * t * slope {
            return Ok((t, k));
        }
        finite &= v.is_finite();
        t *= 0.5;
    }
    Err(Refused::Exhausted { finite })
}

#[derive(Debug)]
pub(crate) struct Fit {
    pub(crate) weights: Vec<f64>,
    pub(crate) iterations: usize,
    pub(crate) backtracks: usize,
    pub(crate) objective: f64,
    pub(crate) max_gradient: f64,
}

/// Why a descent ended without converging. Only these two can be continued, and only by
/// `newton_polish`; everything else is `Halt::Fatal` in every mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stalled {
    /// No step length gave a sufficient decrease; every trial objective was finite.
    LineSearch,
    /// The iterations ran out after this many accepted steps in a row below the rounding.
    Iterations { creep: usize },
}

impl Stalled {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::LineSearch => "line-search",
            Self::Iterations { .. } => "iterations",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::LineSearch => "line search failed",
            Self::Iterations { .. } => "Newton did not converge",
        }
    }
}

/// The last iterate of a stalled descent.
#[derive(Debug)]
pub(crate) struct Stall {
    reason: Stalled,
    weights: Vec<f64>,
    iterations: usize,
    backtracks: usize,
}

#[derive(Debug)]
enum Halt {
    Stalled(Stall),
    Fatal(io::Error),
}

impl From<io::Error> for Halt {
    fn from(error: io::Error) -> Self {
        Self::Fatal(error)
    }
}

/// Damped Newton from `init`. Convergence is checked before every direction and after
/// the last allowed update; failure to converge within `max_iterations` stops.
pub(crate) fn newton(data: &[Example], init: Vec<f64>, max_iterations: usize) -> Result<Fit> {
    descend(data, init, max_iterations).map_err(|halt| match halt {
        Halt::Stalled(at) => stop(at.reason.message()),
        Halt::Fatal(error) => error,
    })
}

fn descend(
    data: &[Example],
    init: Vec<f64>,
    max_iterations: usize,
) -> std::result::Result<Fit, Halt> {
    let n = init.len();
    if data.is_empty() || data.iter().any(|e| e.x.iter().any(|x| x.len() != n)) {
        return Err(stop("no rows or a row of another dimension").into());
    }
    let mut w = init;
    let mut h = vec![0.0; n * n];
    let (mut iterations, mut backtracks, mut creep) = (0, 0, 0);
    loop {
        let (f, g) = evaluate(&w, data, Some(&mut h));
        if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(stop("non-finite objective or gradient").into());
        }
        let max_gradient = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if max_gradient <= TOLERANCE {
            return Ok(Fit {
                weights: w,
                iterations,
                backtracks,
                objective: f,
                max_gradient,
            });
        }
        if iterations == max_iterations {
            return Err(Halt::Stalled(Stall {
                reason: Stalled::Iterations { creep },
                weights: w,
                iterations,
                backtracks,
            }));
        }
        let minus: Vec<f64> = g.iter().map(|v| -v).collect();
        let d = cholesky_solve(&h, &minus)?;
        let slope = dot(&g, &d);
        let step = |t: f64| -> Vec<f64> { w.iter().zip(&d).map(|(a, b)| a + t * b).collect() };
        let (t, k) = match armijo(f, slope, |t| evaluate(&step(t), data, None).0) {
            Ok(found) => found,
            Err(refused) => {
                return Err(match refused.stalled() {
                    Some(reason) => Halt::Stalled(Stall {
                        reason,
                        weights: w,
                        iterations,
                        backtracks,
                    }),
                    None => stop(refused.message()).into(),
                });
            }
        };
        w = step(t);
        if !in_range(&w) {
            return Err(stop("weights out of range").into());
        }
        creep = crept(creep, -slope, f);
        backtracks += k;
        iterations += 1;
    }
}

fn in_range(w: &[f64]) -> bool {
    w.iter().all(|v| v.is_finite() && v.abs() <= MAX_WEIGHT)
}

/// A finite, strictly positive predicted decrease that the rounding of `f` hides.
fn below_resolution(predicted: f64, f: f64) -> bool {
    f.is_finite() && predicted > 0.0 && predicted <= RESOLUTION * f.abs().max(1.0)
}

/// The run of accepted steps below the rounding; any other step ends it.
fn crept(run: usize, predicted: f64, f: f64) -> usize {
    if below_resolution(predicted, f) {
        run + 1
    } else {
        0
    }
}

/// What the polish saw: values at its start and after every update.
#[derive(Debug, Default)]
pub(crate) struct Trace {
    pub(crate) objectives: Vec<f64>,
    pub(crate) gradients: Vec<f64>,
    pub(crate) predicted: Vec<f64>,
}

/// Objective, gradient and largest |gradient| from one evaluation; `Err` if any of them
/// or the Hessian `h` is not finite.
fn finite(
    (f, g): (f64, Vec<f64>),
    h: &[f64],
) -> std::result::Result<(f64, Vec<f64>, f64), &'static str> {
    if f.is_finite() && g.iter().chain(h.iter()).all(|v| v.is_finite()) {
        let max_gradient = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        Ok((f, g, max_gradient))
    } else {
        Err("non-finite objective, gradient or Hessian")
    }
}

/// At most MAX_POLISH full Newton steps from a stalled iterate. Each needs a predicted
/// decrease below the rounding of the objective, must shrink the largest gradient, and
/// must not raise the objective over its start by more than MAX_RISE. `Err` names
/// the condition that failed; no weights leave this function unless they converged.
/// `at` is the objective and gradient at some weights, and writes the Hessian.
fn polish(
    mut at: impl FnMut(&[f64], &mut [f64]) -> (f64, Vec<f64>),
    start: &Stall,
    trace: &mut Trace,
) -> std::result::Result<Fit, &'static str> {
    if matches!(start.reason, Stalled::Iterations { creep } if creep < MIN_CREEP) {
        return Err("the iterations ran out without a stall");
    }
    let mut w = start.weights.clone();
    if !in_range(&w) {
        return Err("weights out of range");
    }
    let mut h = vec![0.0; w.len() * w.len()];
    let (first, mut g, mut max_gradient) = finite(at(&w, &mut h), &h)?;
    let mut f = first;
    trace.objectives.push(f);
    trace.gradients.push(max_gradient);
    for _ in 0..MAX_POLISH {
        let minus: Vec<f64> = g.iter().map(|v| -v).collect();
        let d = cholesky_solve(&h, &minus).map_err(|_| "no finite Newton direction")?;
        let predicted = -dot(&g, &d);
        trace.predicted.push(predicted);
        if !below_resolution(predicted, f) {
            return Err("the predicted decrease is not positive and below the rounding");
        }
        for (a, b) in w.iter_mut().zip(&d) {
            *a += b;
        }
        if !in_range(&w) {
            return Err("weights out of range");
        }
        let before = max_gradient;
        (f, g, max_gradient) = finite(at(&w, &mut h), &h)?;
        trace.objectives.push(f);
        trace.gradients.push(max_gradient);
        // Every value is finite here, so no comparison can be decided by a NaN.
        if max_gradient >= before {
            return Err("the gradient did not shrink");
        }
        if f - first > MAX_RISE * first.abs().max(1.0) {
            return Err("the objective rose");
        }
        if max_gradient <= TOLERANCE {
            return Ok(Fit {
                weights: w,
                iterations: start.iterations,
                backtracks: start.backtracks,
                objective: f,
                max_gradient,
            });
        }
    }
    Err("not converged after the last allowed update")
}

fn joined(values: &[f64]) -> String {
    let values: Vec<_> = values.iter().map(f64::to_string).collect();
    values.join(",")
}

/// `newton`, continued by `polish` if and only if the descent stalled. Returns why it
/// stalled, if it did. A failed polish is the original stop with what the polish saw.
pub(crate) fn newton_polish(
    data: &[Example],
    init: Vec<f64>,
    max_iterations: usize,
) -> Result<(Fit, Option<(Stalled, Trace)>)> {
    let at = match descend(data, init, max_iterations) {
        Ok(fit) => return Ok((fit, None)),
        Err(Halt::Fatal(error)) => return Err(error),
        Err(Halt::Stalled(at)) => at,
    };
    let mut trace = Trace::default();
    match polish(|w, h| evaluate(w, data, Some(h)), &at, &mut trace) {
        Ok(fit) => Ok((fit, Some((at.reason, trace)))),
        Err(refused) => Err(stop(&format!(
            "{}; {POLISH} refused: {refused}; iterations={} updates={} gradients={} predicted={}",
            at.reason.message(),
            at.iterations,
            trace.gradients.len().saturating_sub(1),
            joined(&trace.gradients),
            joined(&trace.predicted),
        ))),
    }
}

/// The `FIT2` record of a `newton-polish-v1` fit. `iterations` and `backtracks` are those
/// of the descent; the lists are the polish's values, `-` without one.
pub(crate) fn record(fit: &Fit, polished: Option<&(Stalled, Trace)>) -> String {
    let (reason, updates, lists) = match polished {
        None => ("none", 0, ["-"; 3].map(str::to_string)),
        Some((reason, t)) => (
            reason.name(),
            t.predicted.len(),
            [&t.predicted, &t.gradients, &t.objectives].map(|v| joined(v)),
        ),
    };
    format!(
        "FIT2 solver={POLISH} stalled={reason} iterations={} backtracks={} updates={updates} \
         predicted={} gradients={} objectives={} objective={} max_gradient={}",
        fit.iterations,
        fit.backtracks,
        lists[0],
        lists[1],
        lists[2],
        fit.objective,
        fit.max_gradient
    )
}

pub(crate) struct Model {
    kind: Kind,
    weights: Vec<f64>,
}

impl Model {
    pub(crate) fn fit(kind: Kind, data: &[Example]) -> Result<(Self, Fit)> {
        let fit = newton(data, vec![0.0; kind.dims()], MAX_ITERATIONS)?;
        let model = Self {
            kind,
            weights: fit.weights.clone(),
        };
        Ok((model, fit))
    }

    /// The model of `newton_polish` and its record.
    pub(crate) fn fit_polish(kind: Kind, data: &[Example]) -> Result<(Self, Fit, String)> {
        let (fit, polished) = newton_polish(data, vec![0.0; kind.dims()], MAX_ITERATIONS)?;
        let record = record(&fit, polished.as_ref());
        let model = Self {
            kind,
            weights: fit.weights.clone(),
        };
        Ok((model, fit, record))
    }

    /// Objective and largest |gradient| of these exact weights on training rows. No fit.
    pub(crate) fn stationarity(&self, data: &[Example]) -> Result<(f64, f64)> {
        let n = self.weights.len();
        if data.is_empty() || data.iter().any(|e| e.x.iter().any(|x| x.len() != n)) {
            return Err(stop("no rows or a row of another dimension"));
        }
        // `evaluate` sums f and g the same way with and without the Hessian.
        let (f, g) = evaluate(&self.weights, data, None);
        if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(stop("non-finite objective or gradient"));
        }
        Ok((f, g.iter().fold(0.0f64, |m, v| m.max(v.abs()))))
    }

    pub(crate) fn encode(&self) -> String {
        let w: Vec<_> = self.weights.iter().map(f64::to_string).collect();
        format!("{} {}", self.kind.model(), w.join(" "))
    }

    pub(crate) fn decode(row: &str) -> Result<Self> {
        let kind = Kind::of_model(row).ok_or_else(invalid)?;
        let weights = row
            .split_ascii_whitespace()
            .skip(1)
            .map(|s| {
                let w: f64 = s.parse().map_err(|_| invalid())?;
                if w.is_finite() && w.abs() <= MAX_WEIGHT {
                    Ok(w)
                } else {
                    Err(invalid())
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if weights.len() != kind.dims() {
            return Err(invalid());
        }
        Ok(Self { kind, weights })
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    /// `S1 best id:score ...`, ascending IDs; exact ties go to the lowest ID.
    pub(crate) fn predict(&self, candidates: &Candidates) -> String {
        let scores: Vec<f64> = candidates
            .iter()
            .map(|(_, x)| dot(&self.weights, x))
            .collect();
        let mut best = 0;
        let mut fields = Vec::with_capacity(candidates.len());
        for (i, ((id, _), score)) in candidates.iter().zip(&scores).enumerate() {
            if *score > scores[best] {
                best = i;
            }
            fields.push(format!("{id}:{score}"));
        }
        format!("S1 {} {}", candidates[best].0, fields.join(" "))
    }
}

#[cfg(test)]
mod tests;
