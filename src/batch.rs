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

/// Armijo backtracking from step 1, halving at most MAX_BACKTRACKS times.
/// Returns the accepted step and the number of halvings.
pub(crate) fn armijo(f0: f64, slope: f64, mut f: impl FnMut(f64) -> f64) -> Result<(f64, usize)> {
    if !(f0.is_finite() && slope.is_finite() && slope < 0.0) {
        return Err(stop("not a descent direction"));
    }
    let mut t = 1.0;
    for k in 0..=MAX_BACKTRACKS {
        let v = f(t);
        if v.is_finite() && v <= f0 + ARMIJO * t * slope {
            return Ok((t, k));
        }
        t *= 0.5;
    }
    Err(stop("line search failed"))
}

#[derive(Debug)]
pub(crate) struct Fit {
    pub(crate) weights: Vec<f64>,
    pub(crate) iterations: usize,
    pub(crate) backtracks: usize,
    pub(crate) objective: f64,
    pub(crate) max_gradient: f64,
}

/// Damped Newton from `init`. Convergence is checked before every direction and after
/// the last allowed update; failure to converge within `max_iterations` stops.
pub(crate) fn newton(data: &[Example], init: Vec<f64>, max_iterations: usize) -> Result<Fit> {
    let n = init.len();
    if data.is_empty() || data.iter().any(|e| e.x.iter().any(|x| x.len() != n)) {
        return Err(stop("no rows or a row of another dimension"));
    }
    let mut w = init;
    let mut h = vec![0.0; n * n];
    let (mut iterations, mut backtracks) = (0, 0);
    loop {
        let (f, g) = evaluate(&w, data, Some(&mut h));
        if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(stop("non-finite objective or gradient"));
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
            return Err(stop("Newton did not converge"));
        }
        let minus: Vec<f64> = g.iter().map(|v| -v).collect();
        let d = cholesky_solve(&h, &minus)?;
        let slope = dot(&g, &d);
        let step = |t: f64| -> Vec<f64> { w.iter().zip(&d).map(|(a, b)| a + t * b).collect() };
        let (t, k) = armijo(f, slope, |t| evaluate(&step(t), data, None).0)?;
        w = step(t);
        if w.iter().any(|v| !v.is_finite() || v.abs() > MAX_WEIGHT) {
            return Err(stop("weights out of range"));
        }
        backtracks += k;
        iterations += 1;
    }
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
