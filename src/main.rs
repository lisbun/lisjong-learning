mod batch;
mod discard;
mod neural;

use batch::Kind;
use discard::{Decision, Format, Model, V1, V2};
use std::env;
use std::fs::File;
use std::io::{self, BufRead, ErrorKind::InvalidData, Read, Write};
use std::path::Path;

fn row(input: &mut impl BufRead) -> io::Result<Option<String>> {
    row_limited(input, 1025)
}

/// One newline-terminated row shorter than `limit` bytes (newline included).
fn row_limited(input: &mut impl BufRead, limit: u64) -> io::Result<Option<String>> {
    let mut line = String::new();
    match input.take(limit).read_line(&mut line)? {
        0 => Ok(None),
        n if n as u64 == limit => Err(io::Error::new(InvalidData, "oversized row")),
        _ if line.ends_with('\n') => Ok(Some(line)),
        _ => Err(io::Error::new(InvalidData, "truncated row")),
    }
}

fn fit_version<const N: usize>(
    mut input: impl BufRead,
    path: &Path,
    expected: usize,
) -> io::Result<()>
where
    Decision<N>: Format,
{
    let mut model = Model::<N>::default();
    for _ in 0..expected {
        let line =
            row(&mut input)?.ok_or_else(|| io::Error::new(InvalidData, "missing training row"))?;
        model.update(&line)?;
    }
    if expected == 0 || row(&mut input)?.is_some() {
        return Err(io::Error::new(InvalidData, "invalid training row count"));
    }
    let encoded = model.encode();
    Model::<N>::decode(&encoded)?;
    // No output until every row passes. Never replace an existing artifact.
    let mut file = File::create_new(path)?;
    writeln!(file, "{encoded}")?;
    file.sync_all()
}

/// v1 rows (`T1`) only. Unchanged contract of the initial run.
fn fit(input: impl BufRead, path: &Path, expected: usize) -> io::Result<()> {
    fit_version::<8>(input, path, expected)
}

/// v2 rows (`T2`) only. A separate subcommand, so v1 callers can never get a v2 model.
fn fit_v2(input: impl BufRead, path: &Path, expected: usize) -> io::Result<()> {
    fit_version::<9>(input, path, expected)
}

/// The batch Newton fit of C0 (`T1` rows), C2 (`T3`) or C3 (`T4`, Issue #25). The model file
/// appears only after every row passes and the fit converged; the fit record follows on
/// stdout as `FIT1 iterations=.. backtracks=.. objective=.. max_gradient=..`.
fn fit_batch(
    kind: Kind,
    input: impl BufRead,
    path: &Path,
    expected: usize,
    mut output: impl Write,
) -> io::Result<()> {
    let data = batch_rows(kind, input, expected)?;
    let (model, fit) = batch::Model::fit(kind, &data)?;
    let encoded = model.encode();
    batch::Model::decode(&encoded)?;
    let mut file = File::create_new(path)?;
    writeln!(file, "{encoded}")?;
    file.sync_all()?;
    writeln!(
        output,
        "FIT1 iterations={} backtracks={} objective={} max_gradient={}",
        fit.iterations, fit.backtracks, fit.objective, fit.max_gradient
    )?;
    output.flush()
}

/// The same fit in the explicit `newton-polish-v1` mode (Issue #25), with a `FIT2` record.
/// The weights are evaluated once more from their saved form before the file is created.
fn fit_batch_polish(
    kind: Kind,
    input: impl BufRead,
    path: &Path,
    expected: usize,
    mut output: impl Write,
) -> io::Result<()> {
    let data = batch_rows(kind, input, expected)?;
    let (model, fit, record) = batch::Model::fit_polish(kind, &data)?;
    let encoded = model.encode();
    let again = batch::Model::decode(&encoded)?.stationarity(&data)?;
    if again != (fit.objective, fit.max_gradient) || again.1 > batch::TOLERANCE {
        return Err(io::Error::new(
            InvalidData,
            "the saved weights do not reproduce the converged fit",
        ));
    }
    let mut file = File::create_new(path)?;
    writeln!(file, "{encoded}")?;
    file.sync_all()?;
    writeln!(output, "{record}")?;
    output.flush()
}

/// `CHECK1 objective=.. max_gradient=..` of a saved batch model on its training rows.
/// Evaluates once; never fits and never writes a file.
fn check_fit(
    model: &str,
    input: impl BufRead,
    expected: usize,
    mut output: impl Write,
) -> io::Result<()> {
    let model = batch::Model::decode(model)?;
    let data = batch_rows(model.kind(), input, expected)?;
    let (objective, max_gradient) = model.stationarity(&data)?;
    writeln!(
        output,
        "CHECK1 objective={objective} max_gradient={max_gradient}"
    )?;
    output.flush()
}

/// Exactly `expected` training rows of the kind, and nothing after them.
fn batch_rows(
    kind: Kind,
    mut input: impl BufRead,
    expected: usize,
) -> io::Result<Vec<batch::Example>> {
    let mut data = Vec::with_capacity(expected);
    for _ in 0..expected {
        let line = row_limited(&mut input, kind.max_row())?
            .ok_or_else(|| io::Error::new(InvalidData, "missing training row"))?;
        data.push(batch::example(kind, &line)?);
    }
    if expected == 0 || row_limited(&mut input, kind.max_row())?.is_some() {
        return Err(io::Error::new(InvalidData, "invalid training row count"));
    }
    Ok(data)
}

fn serve_batch(
    model: batch::Model,
    mut input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    writeln!(output, "READY1")?;
    output.flush()?;
    while let Some(line) = row_limited(&mut input, model.kind().max_row())? {
        let candidates = batch::parse(model.kind(), &line)?;
        writeln!(output, "{}", model.predict(&candidates))?;
        output.flush()?;
    }
    Ok(())
}

fn serve<const N: usize>(
    model: Model<N>,
    mut input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()>
where
    Decision<N>: Format,
{
    writeln!(output, "READY1")?;
    output.flush()?;
    while let Some(line) = row(&mut input)? {
        let decision = Decision::<N>::parse(&line)?;
        writeln!(output, "{}", model.predict(&decision))?;
        output.flush()?;
    }
    Ok(())
}

fn score(mut input: impl BufRead, output: impl Write) -> io::Result<()> {
    // The host verifies the model digest and sends those exact bytes once.
    // The header's version fixes the only request format this stream accepts.
    let header = row(&mut input)?.ok_or_else(|| io::Error::new(InvalidData, "missing model"))?;
    if Kind::of_model(&header).is_some() {
        return serve_batch(batch::Model::decode(&header)?, input, output);
    }
    match header.split_ascii_whitespace().next() {
        Some(V2::MODEL) => serve(Model::<9>::decode(&header)?, input, output),
        _ => serve(Model::<8>::decode(&header)?, input, output),
    }
}

/// Issue #17 diagnosis only: the v1 feature vectors of label-free `D1` requests.
/// Takes no model and no label; the play and fit paths are unchanged.
fn features(mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    while let Some(line) = row(&mut input)? {
        writeln!(output, "{}", V1::parse(&line)?.describe())?;
    }
    output.flush()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let input = io::stdin().lock();
    match args.as_slice() {
        [cmd, path, count] if cmd == "fit" => {
            let expected = count
                .to_str()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| io::Error::new(InvalidData, "invalid row count"))?;
            fit(input, Path::new(path), expected)
        }
        [cmd, path, count] if cmd == "fit-v2" => {
            let expected = count
                .to_str()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| io::Error::new(InvalidData, "invalid row count"))?;
            fit_v2(input, Path::new(path), expected)
        }
        [cmd, path, count, mode @ ..]
            if (cmd == "fit-batch-local"
                || cmd == "fit-batch-semantic"
                || cmd == "fit-batch-semantic-v2")
                && (mode.is_empty() || (mode.len() == 1 && mode[0] == batch::POLISH)) =>
        {
            let kind = if cmd == "fit-batch-local" {
                Kind::Local
            } else if cmd == "fit-batch-semantic" {
                Kind::Semantic
            } else {
                Kind::Tanyao
            };
            let expected = count
                .to_str()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| io::Error::new(InvalidData, "invalid row count"))?;
            let (path, output) = (Path::new(path), io::stdout().lock());
            if mode.is_empty() {
                fit_batch(kind, input, path, expected, output)
            } else {
                fit_batch_polish(kind, input, path, expected, output)
            }
        }
        [cmd, path, count] if cmd == "check-fit" => {
            let expected = count
                .to_str()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| io::Error::new(InvalidData, "invalid row count"))?;
            let model = std::fs::read_to_string(path)?;
            check_fit(&model, input, expected, io::stdout().lock())
        }
        [cmd] if cmd == "score" => score(input, io::stdout().lock()),
        [cmd] if cmd == "score-neural" => neural::serve(input, io::stdout().lock()),
        [cmd] if cmd == "features" => features(input, io::stdout().lock()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: lisjong-learning fit NEW_MODEL_PATH ROW_COUNT | fit-v2 NEW_MODEL_PATH ROW_COUNT | fit-batch-local NEW_MODEL_PATH ROW_COUNT | fit-batch-semantic NEW_MODEL_PATH ROW_COUNT | fit-batch-semantic-v2 NEW_MODEL_PATH ROW_COUNT | (a fit-batch command) newton-polish-v1 | check-fit MODEL_PATH ROW_COUNT | score | features | score-neural",
        )),
    }
}

#[cfg(test)]
mod tests;
