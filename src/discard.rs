//! One update per teacher decision. The scorer never takes a label or a game ID.
use std::io::{self, ErrorKind::InvalidData};

type Result<T> = io::Result<T>;

fn invalid() -> io::Error {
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

fn list(s: &str) -> Result<Vec<u8>> {
    s.split(',').map(number).collect()
}

const N: usize = 8;
type Features = [f64; N];

pub(crate) struct Decision {
    candidates: Vec<(u8, Features)>,
}

impl Decision {
    // The caller supplies the exact legal subset. Never synthesize a missing action.
    pub(crate) fn parse(row: &str) -> Result<Self> {
        let fields: Vec<_> = row.split_ascii_whitespace().collect();
        let ["D1", draw, hand, legal] = fields.as_slice() else {
            return Err(invalid());
        };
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
        Ok(Self { candidates })
    }
}

// Local shape around the discarded kind, counting red and ordinary fives together.
fn features(counts: &[u8; 34], tile: u8, tsumogiri: bool) -> Features {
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

const VERSION: &str = "discard-linear-v1";
const RATE: f64 = 0.05;

#[derive(Default)]
pub(crate) struct Model([f64; N]);

impl Model {
    fn logits(&self, d: &Decision) -> Vec<f64> {
        d.candidates
            .iter()
            .map(|(_, x)| self.0.iter().zip(x).map(|(w, f)| w * f).sum())
            .collect()
    }

    pub(crate) fn update(&mut self, row: &str) -> Result<()> {
        let (label, request) = row
            .strip_prefix("T1 ")
            .and_then(|r| r.split_once(' '))
            .ok_or_else(invalid)?;
        let teacher = number(label)?;
        let d = Decision::parse(request)?;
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
        format!("{VERSION} {}", self.0.map(|x| x.to_string()).join(" "))
    }

    pub(crate) fn decode(row: &str) -> Result<Self> {
        let mut fields = row.split_ascii_whitespace();
        if fields.next() != Some(VERSION) {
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

    pub(crate) fn predict(&self, d: &Decision) -> String {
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
