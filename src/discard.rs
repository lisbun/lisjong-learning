//! One update per teacher decision. The scorer never takes a label or a game ID.
use std::io::{self, ErrorKind::InvalidData};

type Result<T> = io::Result<T>;

pub(crate) fn invalid() -> io::Error {
    io::Error::new(InvalidData, "invalid discard decision, label or model")
}

// 0..=33: man, pin, sou, honors. 34..=36: red fives.
// An action is 2 * tile + tsumogiri. It is never a legal-list offset.
fn kind(tile: u8) -> usize {
    match tile {
        34..=36 => usize::from(tile - 34) * 9 + 4,
        _ => usize::from(tile),
    }
}

fn number(s: &str) -> Result<u8> {
    s.parse().map_err(|_| invalid())
}

pub(crate) fn list(s: &str) -> Result<Vec<u8>> {
    s.split(',').map(number).collect()
}

/// v1: the eight local-shape features. v2 appends one riichi genbutsu flag (Issue #15).
pub(crate) type V1 = Decision<8>;
pub(crate) type V2 = Decision<9>;

pub(crate) struct Decision<const N: usize> {
    candidates: Vec<(u8, [f64; N])>,
}

/// One protocol version: request parser, label prefix and model header.
/// A model of one version never reads another version's requests or labels.
pub(crate) trait Format: Sized {
    const MODEL: &'static str;
    const LABEL: &'static str;
    fn parse(row: &str) -> Result<Self>;
}

// The caller supplies the exact legal subset. Never synthesize a missing action.
pub(crate) fn shape_candidates(draw: &str, hand: &str, legal: &str) -> Result<Vec<(u8, [f64; 8])>> {
    let draw = number(draw)?;
    let hand = list(hand)?;
    let mut actions = list(legal)?;
    if !matches!(hand.len(), 2 | 5 | 8 | 11 | 14)
        || !hand.contains(&draw)
        || !(2..=hand.len()).contains(&actions.len())
    {
        return Err(invalid());
    }
    let mut counts = [0u8; 34];
    for &tile in &hand {
        if tile > 36 || (tile >= 34 && hand.iter().filter(|&&v| v == tile).count() > 1) {
            return Err(invalid());
        }
        let n = &mut counts[kind(tile)];
        *n += 1;
        if *n > 4 {
            return Err(invalid());
        }
    }
    actions.sort_unstable();
    if actions.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid());
    }
    let mut candidates = Vec::with_capacity(actions.len());
    for id in actions {
        let (tile, tsumogiri) = (id / 2, id % 2 == 1);
        let copies = hand.iter().filter(|&&v| v == tile).count();
        if (tsumogiri && tile != draw) || (!tsumogiri && copies <= usize::from(tile == draw)) {
            return Err(invalid());
        }
        candidates.push((id, features(&counts, tile, tsumogiri)));
    }
    Ok(candidates)
}

impl Format for V1 {
    const MODEL: &'static str = "discard-linear-v1";
    const LABEL: &'static str = "T1 ";

    fn parse(row: &str) -> Result<Self> {
        let fields: Vec<_> = row.split_ascii_whitespace().collect();
        let ["D1", draw, hand, legal] = fields.as_slice() else {
            return Err(invalid());
        };
        Ok(Self {
            candidates: shape_candidates(draw, hand, legal)?,
        })
    }
}

impl<const N: usize> Decision<N> {
    /// `F1` and each candidate's `action:f1,..,fN`, ascending action IDs (Issue #17
    /// diagnosis). The exact vectors the model scores; no label, no model.
    pub(crate) fn describe(&self) -> String {
        let fields: Vec<_> = self
            .candidates
            .iter()
            .map(|(id, x)| format!("{id}:{}", x.map(|f| f.to_string()).join(",")))
            .collect();
        format!("F1 {}", fields.join(" "))
    }
}

// Base tile kinds 0..=33 found in every riichi player's river: ascending, unique and in
// canonical decimal, or `-` for none. The host derives it from public rivers only.
fn safe_kinds(field: &str) -> Result<[bool; 34]> {
    let mut safe = [false; 34];
    if field == "-" {
        return Ok(safe);
    }
    let mut last = None;
    for s in field.split(',') {
        let kind = number(s)?;
        if kind > 33 || s != kind.to_string() || last.is_some_and(|v| v >= kind) {
            return Err(invalid());
        }
        safe[usize::from(kind)] = true;
        last = Some(kind);
    }
    Ok(safe)
}

impl Format for V2 {
    const MODEL: &'static str = "discard-linear-v2";
    const LABEL: &'static str = "T2 ";

    fn parse(row: &str) -> Result<Self> {
        let fields: Vec<_> = row.split_ascii_whitespace().collect();
        let ["D2", draw, hand, legal, safe] = fields.as_slice() else {
            return Err(invalid());
        };
        let safe = safe_kinds(safe)?;
        let candidates = shape_candidates(draw, hand, legal)?
            .into_iter()
            .map(|(id, shape)| {
                let mut x = [0.; 9];
                x[..8].copy_from_slice(&shape);
                // Red and ordinary fives, hand and tsumogiri share their base kind's flag.
                x[8] = f64::from(safe[kind(id / 2)]);
                (id, x)
            })
            .collect();
        Ok(Self { candidates })
    }
}

// Local shape around the discarded kind, counting red and ordinary fives together.
fn features(counts: &[u8; 34], tile: u8, tsumogiri: bool) -> [f64; 8] {
    let i = kind(tile);
    let honor = i >= 27;
    let neighbor = |delta: isize| {
        !honor
            && i.checked_add_signed(delta)
                .is_some_and(|j| j / 9 == i / 9 && counts[j] > 0)
    };
    let adjacent = u8::from(neighbor(-1)) + u8::from(neighbor(1));
    let gap = u8::from(neighbor(-2)) + u8::from(neighbor(2));
    let in_run = (neighbor(-2) && neighbor(-1))
        || (neighbor(-1) && neighbor(1))
        || (neighbor(1) && neighbor(2));
    [
        f64::from(honor),
        f64::from(!honor && matches!(i % 9, 0 | 8)),
        f64::from(tile >= 34),
        f64::from(tsumogiri),
        f64::from(counts[i] - 1),
        f64::from(adjacent),
        f64::from(gap),
        f64::from(in_run),
    ]
}

const RATE: f64 = 0.05;

/// One generic implementation: v1 keeps the original v1 arithmetic and its order.
pub(crate) struct Model<const N: usize>([f64; N]);

impl<const N: usize> Default for Model<N> {
    fn default() -> Self {
        Self([0.; N])
    }
}

impl<const N: usize> Model<N>
where
    Decision<N>: Format,
{
    fn logits(&self, d: &Decision<N>) -> Vec<f64> {
        d.candidates
            .iter()
            .map(|(_, x)| self.0.iter().zip(x).map(|(w, f)| w * f).sum())
            .collect()
    }

    pub(crate) fn update(&mut self, row: &str) -> Result<()> {
        let (label, request) = row
            .strip_prefix(<Decision<N>>::LABEL)
            .and_then(|r| r.split_once(' '))
            .ok_or_else(invalid)?;
        let teacher = number(label)?;
        let d = <Decision<N>>::parse(request)?;
        if !d.candidates.iter().any(|(id, _)| *id == teacher) {
            return Err(invalid());
        }
        let mut exp = self.logits(&d);
        let max = exp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut exp {
            *v = (*v - max).exp();
        }
        let z: f64 = exp.iter().sum();
        for ((id, x), e) in d.candidates.iter().zip(exp) {
            let scale = RATE * (f64::from(*id == teacher) - e / z);
            for (w, f) in self.0.iter_mut().zip(x) {
                *w += scale * f;
            }
        }
        Ok(())
    }

    pub(crate) fn encode(&self) -> String {
        format!(
            "{} {}",
            <Decision<N>>::MODEL,
            self.0.map(|x| x.to_string()).join(" ")
        )
    }

    pub(crate) fn decode(row: &str) -> Result<Self> {
        let mut fields = row.split_ascii_whitespace();
        if fields.next() != Some(<Decision<N>>::MODEL) {
            return Err(invalid());
        }
        let mut weights = [0.; N];
        for w in &mut weights {
            let s = fields.next().ok_or_else(invalid)?;
            *w = s.parse::<f64>().map_err(|_| invalid())?;
            if !w.is_finite() || w.abs() > 1e6 {
                return Err(invalid());
            }
        }
        if fields.next().is_some() {
            return Err(invalid());
        }
        Ok(Self(weights))
    }

    pub(crate) fn predict(&self, d: &Decision<N>) -> String {
        let scores = self.logits(d);
        let mut best = 0;
        let mut fields = Vec::new();
        // Ascending action IDs and strict comparison make ties order-independent.
        for (i, ((id, _), score)) in d.candidates.iter().zip(&scores).enumerate() {
            if *score > scores[best] {
                best = i;
            }
            fields.push(format!("{id}:{score}"));
        }
        format!("S1 {} {}", d.candidates[best].0, fields.join(" "))
    }
}
