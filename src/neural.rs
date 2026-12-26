//! lisjong-project #155 T1 stage B: scoring with a network of one hidden layer.
//!
//! hidden = relu(C shared + c0 + D candidate); score = o hidden + o0
//!
//! The stream is binary, because a decision has hundreds of columns. It begins with the
//! model: one text header, then its f32 weights (little endian) in the order C (by row),
//! c0, D (by row), o, o0. A request is the number of candidates (u32), their action IDs
//! (u32, strictly ascending), the shared columns and the candidate columns (f32). The
//! answer is the text line of the linear models: `S1 best id:score ...`.
//!
//! The arithmetic is f64 on the f32 values. Any malformed or non-finite value stops.
use std::io::{self, BufRead, ErrorKind, Read, Write};

pub(crate) const MODEL: &str = "candidate-mlp-v1";
const MAX_COLUMNS: usize = 4096;
const MAX_WIDTH: usize = 4096;
const MAX_CANDIDATES: usize = 256;

fn stop(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.to_string())
}

fn floats(input: &mut impl Read, count: usize) -> io::Result<Vec<f64>> {
    let mut bytes = vec![0; 4 * count];
    input.read_exact(&mut bytes)?;
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let value = f32::from_le_bytes(*b);
            if value.is_finite() {
                Ok(f64::from(value))
            } else {
                Err(stop("not a finite value"))
            }
        })
        .collect()
}

pub(crate) struct Network {
    shared: usize,
    candidate: usize,
    shared_weights: Vec<f64>,
    bias: Vec<f64>,
    candidate_weights: Vec<f64>,
    output: Vec<f64>,
    output_bias: f64,
}

impl Network {
    /// `candidate-mlp-v1 SHARED CANDIDATE WIDTH`, a newline, and exactly its weights.
    pub(crate) fn read(input: &mut impl BufRead) -> io::Result<Self> {
        let mut header = String::new();
        input.by_ref().take(128).read_line(&mut header)?;
        let fields: Vec<_> = header
            .strip_suffix('\n')
            .ok_or_else(|| stop("invalid model header"))?
            .split(' ')
            .collect();
        let [MODEL, shared, candidate, width] = fields.as_slice() else {
            return Err(stop("invalid model header"));
        };
        let size = |text: &str, most: usize| match text.parse::<usize>() {
            Ok(n) if (1..=most).contains(&n) && n.to_string() == text => Ok(n),
            _ => Err(stop("invalid model size")),
        };
        let (shared, candidate) = (size(shared, MAX_COLUMNS)?, size(candidate, MAX_COLUMNS)?);
        let width = size(width, MAX_WIDTH)?;
        Ok(Self {
            shared,
            candidate,
            shared_weights: floats(input, shared * width)?,
            bias: floats(input, width)?,
            candidate_weights: floats(input, candidate * width)?,
            output: floats(input, width)?,
            output_bias: floats(input, 1)?[0],
        })
    }

    fn scores(&self, shared: &[f64], candidates: &[f64]) -> io::Result<Vec<f64>> {
        let common: Vec<f64> = self
            .shared_weights
            .chunks_exact(self.shared)
            .zip(&self.bias)
            .map(|(w, b)| b + dot(w, shared))
            .collect();
        candidates
            .chunks_exact(self.candidate)
            .map(|x| {
                let score = self
                    .candidate_weights
                    .chunks_exact(self.candidate)
                    .zip(&common)
                    .zip(&self.output)
                    .map(|((w, c), o)| o * (c + dot(w, x)).max(0.0))
                    .sum::<f64>()
                    + self.output_bias;
                if score.is_finite() {
                    Ok(score)
                } else {
                    Err(stop("not a finite score"))
                }
            })
            .collect()
    }

    /// One request, or None at the end of the stream.
    fn answer(&self, input: &mut impl BufRead) -> io::Result<Option<String>> {
        if input.fill_buf()?.is_empty() {
            return Ok(None);
        }
        let mut word = [0; 4];
        input.read_exact(&mut word)?;
        let count = u32::from_le_bytes(word) as usize;
        if !(1..=MAX_CANDIDATES).contains(&count) {
            return Err(stop("invalid number of candidates"));
        }
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            input.read_exact(&mut word)?;
            ids.push(u32::from_le_bytes(word));
        }
        if !ids.is_sorted_by(|a, b| a < b) {
            return Err(stop("action IDs are not ascending"));
        }
        let shared = floats(input, self.shared)?;
        let scores = self.scores(&shared, &floats(input, count * self.candidate)?)?;
        let mut best = 0;
        for (i, score) in scores.iter().enumerate() {
            if *score > scores[best] {
                best = i; // an exact tie stays with the lowest ID
            }
        }
        let fields: Vec<_> = ids
            .iter()
            .zip(&scores)
            .map(|(id, score)| format!("{id}:{score}"))
            .collect();
        Ok(Some(format!("S1 {} {}", ids[best], fields.join(" "))))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Eight running sums, so that the compiler can use the vector registers.
    let mut sums = [0.0; 8];
    let ((x, x_rest), (y, y_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let rest: f64 = x_rest.iter().zip(y_rest).map(|(p, q)| p * q).sum();
    for (p, q) in x.iter().zip(y) {
        for i in 0..8 {
            sums[i] += p[i] * q[i];
        }
    }
    sums.iter().sum::<f64>() + rest
}

pub(crate) fn serve(mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let network = Network::read(&mut input)?;
    writeln!(output, "READY1")?;
    output.flush()?;
    while let Some(line) = network.answer(&mut input)? {
        writeln!(output, "{line}")?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two shared columns, one candidate column, two hidden units.
    const WEIGHTS: [f32; 11] = [
        1.0, 0.0, 0.0, -1.0, // C
        0.5, 0.0, // c0
        1.0, 2.0, // D
        2.0, -1.0, // o
        0.25, // o0
    ];

    fn model(header: &str, weights: &[f32]) -> Vec<u8> {
        let mut bytes = header.as_bytes().to_vec();
        bytes.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
        bytes
    }

    fn request(ids: &[u32], values: &[f32]) -> Vec<u8> {
        let mut bytes = (ids.len() as u32).to_le_bytes().to_vec();
        bytes.extend(ids.iter().flat_map(|i| i.to_le_bytes()));
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        bytes
    }

    fn run(parts: &[Vec<u8>]) -> io::Result<String> {
        let mut out = Vec::new();
        serve(parts.concat().as_slice(), &mut out)?;
        Ok(String::from_utf8(out).unwrap())
    }

    fn good() -> Vec<u8> {
        model("candidate-mlp-v1 2 1 2\n", &WEIGHTS)
    }

    #[test]
    fn scores_by_hand() {
        // shared (1, 2): common = (1.5, -2). x = 1 gives (2.5, 0) -> 5.25;
        // x = 3 gives (4.5, 4) -> 5.25, an exact tie; x = -2 gives (0, 0) -> 0.25.
        let text = run(&[good(), request(&[4, 7, 9], &[1.0, 2.0, 1.0, 3.0, -2.0])]).unwrap();
        assert_eq!(text, "READY1\nS1 4 4:5.25 7:5.25 9:0.25\n");
        let text = run(&[good(), request(&[3, 8], &[1.0, 2.0, -2.0, 1.0])]).unwrap();
        assert!(text.ends_with("S1 8 3:0.25 8:5.25\n"));
    }

    #[test]
    fn dot_covers_every_length() {
        for n in 0..40 {
            let a: Vec<f64> = (0..n).map(f64::from).collect();
            let expected: f64 = a.iter().map(|x| x * x).sum();
            assert_eq!(dot(&a, &a), expected);
        }
    }

    #[test]
    fn malformed_streams_stop() {
        let two = [1.0, 2.0, 1.0, 3.0];
        let short = request(&[1, 2], &two[..3]);
        for bad in [
            vec![model("candidate-mlp-v2 2 1 2\n", &WEIGHTS)],
            vec![model("candidate-mlp-v1 2 1 02\n", &WEIGHTS)],
            vec![model("candidate-mlp-v1 2 1 0\n", &WEIGHTS)],
            vec![model("candidate-mlp-v1 2 1 2", &WEIGHTS)],
            vec![model("candidate-mlp-v1 2 1 2\n", &WEIGHTS[..10])],
            vec![model("candidate-mlp-v1 2 1 2\n", &[f32::NAN; 11])],
            vec![good(), request(&[], &two)],
            vec![good(), request(&[2, 1], &two)],
            vec![good(), request(&[1, 1], &two)],
            vec![good(), short],
            vec![good(), request(&[1, 2], &[f32::INFINITY, 2.0, 1.0, 3.0])],
        ] {
            assert!(run(&bad).is_err());
        }
    }
}
