//! Exercise the real worker with the exact synthetic exchange used by adapters/test_discard.py.
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn score_worker_matches_host_fixture() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lisjong-learning"))
        .arg("score")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let model = b"discard-linear-v1 0 0 10 20 1 0 0 0\n";
    let request = b"D1 4 4,4,8,27,34 8,9,16,54,68\n";
    stdin.write_all(model).unwrap();
    stdin.write_all(request).unwrap();
    stdin.write_all(request).unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let response = "S1 9 8:2 9:22 16:0 54:0 68:12\n";
    assert_eq!(
        output.stdout,
        format!("READY1\n{response}{response}").as_bytes()
    );
}
