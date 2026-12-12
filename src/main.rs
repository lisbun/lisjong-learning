mod discard;

use discard::{Decision, Model};
use std::env;
use std::fs::File;
use std::io::{self, BufRead, ErrorKind::InvalidData, Read, Write};
use std::path::Path;

fn row(input: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    match input.take(1025).read_line(&mut line)? {
        0 => Ok(None),
        1025 => Err(io::Error::new(InvalidData, "oversized row")),
        _ if line.ends_with('\n') => Ok(Some(line)),
        _ => Err(io::Error::new(InvalidData, "truncated row")),
    }
}

fn fit(mut input: impl BufRead, path: &Path, expected: usize) -> io::Result<()> {
    let mut model = Model::default();
    for _ in 0..expected {
        let line =
            row(&mut input)?.ok_or_else(|| io::Error::new(InvalidData, "missing training row"))?;
        model.update(&line)?;
    }
    if expected == 0 || row(&mut input)?.is_some() {
        return Err(io::Error::new(InvalidData, "invalid training row count"));
    }
    let encoded = model.encode();
    Model::decode(&encoded)?;
    // No output until every row passes. Never replace an existing artifact.
    let mut file = File::create_new(path)?;
    writeln!(file, "{encoded}")?;
    file.sync_all()
}

fn score(mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    // The host verifies the model digest and sends those exact bytes once.
    let header = row(&mut input)?.ok_or_else(|| io::Error::new(InvalidData, "missing model"))?;
    let model = Model::decode(&header)?;
    writeln!(output, "READY1")?;
    output.flush()?;
    while let Some(line) = row(&mut input)? {
        let decision = Decision::parse(&line)?;
        writeln!(output, "{}", model.predict(&decision))?;
        output.flush()?;
    }
    Ok(())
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
        [cmd] if cmd == "score" => score(input, io::stdout().lock()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: lisjong-learning fit NEW_MODEL_PATH ROW_COUNT | score",
        )),
    }
}

#[cfg(test)]
mod tests;
