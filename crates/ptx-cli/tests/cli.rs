use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    thread,
};

#[test]
fn inspect_reports_safetensors_metadata() {
    let output = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
        .args([
            "inspect",
            "/hdd/model/Inkling-2-Mini/model-00001-of-00001.safetensors",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["tensor_count"], 1244);
    assert_eq!(report["metadata"]["format"], "pt");
}

#[test]
fn status_reads_json_and_reports_http_failure() {
    for code in [200, 503] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut bytes = Vec::new();
            while !bytes.ends_with(b"\r\n\r\n") {
                let mut buf = [0; 512];
                let n = socket.read(&mut buf).unwrap();
                assert!(n > 0);
                bytes.extend(&buf[..n]);
            }
            assert!(bytes.starts_with(b"GET /v1/engine/state HTTP/1.0\r\n"));
            write!(
                socket,
                "HTTP/1.0 {code} test\r\nConnection: close\r\n\r\n{{\"phase\":\"Idle\"}}"
            )
            .unwrap();
        });
        let out = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
            .args(["status", "--addr", &addr.to_string()])
            .output()
            .unwrap();
        server.join().unwrap();
        assert_eq!(out.status.success(), code == 200);
        if code == 200 {
            let state: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(state["phase"], "Idle");
        } else {
            assert!(String::from_utf8(out.stderr).unwrap().contains("503"));
        }
    }
}

#[test]
fn unsupported_engines_and_bad_options_fail_before_listening() {
    for (args, error) in [
        (&["--engine", "qwen4"][..], "unsupported engine Qwen4"),
        (&["--engine", "nemochonk"], "unsupported engine NemoChonk"),
        (&["--engine", "inkling2"], "--model-path"),
        (&["--max-model-len", "500001"], "--max-model-len"),
        (&["--kv-blocks", "0"], "--kv-blocks"),
        (&["--spec-mode", "other"], "--spec-mode"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_ptx-serve"))
            .arg("serve")
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success() && stderr.contains(error), "{stderr}");
    }
}

#[tokio::test]
async fn mock_startup_preserves_idle_and_can_preload_a_named_model() {
    use std::{process::Stdio, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::TcpStream,
        process::Command,
        time::timeout,
    };

    for (args, expected) in [
        (&["--addr", "127.0.0.1:0"][..], "Idle"),
        (&["--bind", "127.0.0.1:0"], "Idle"),
        (
            &[
                "--engine",
                "mock",
                "--model-path",
                "/does-not-exist",
                "--served-model-name",
                "echo",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
            ],
            "Ready",
        ),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ptx-serve"))
            .arg("serve")
            .args(args)
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        timeout(Duration::from_secs(5), async {
            let mut stderr = BufReader::new(child.stderr.take().unwrap());
            let mut line = String::new();
            stderr.read_line(&mut line).await.unwrap();
            assert!(line.contains(expected), "{line}");
            let addr = line
                .split_once("listening on ")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap();
            let mut socket = TcpStream::connect(addr).await.unwrap();
            socket
                .write_all(b"GET /v1/models HTTP/1.0\r\nHost: localhost\r\n\r\n")
                .await
                .unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).await.unwrap();
            let body: serde_json::Value =
                serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
            if expected == "Idle" {
                assert_eq!(body["data"], serde_json::json!([]));
            } else {
                assert_eq!(body["data"][0]["id"], "echo");
            }
        })
        .await
        .unwrap();
        child.kill().await.unwrap();
    }
}
