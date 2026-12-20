//! Loopback test server. Always reap the CUDA owner, even after an assertion failure.
use serde_json::Value;
use std::{
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
};

pub struct Server(Child, String);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    pub fn start(target: &str, family: &str, args: &[&str]) -> Self {
        let process = Command::new(env!("CARGO_BIN_EXE_ptx-serve"))
            .args([
                "serve",
                "--port",
                "0",
                "--model-path",
                target,
                "--max-model-len",
                "4096",
            ])
            .args(args)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self(process, String::new());
        let mut input = BufReader::new(server.0.stderr.take().unwrap());
        let mut line = String::new();
        let prefix = format!("ptx-serve {family} listening on ");
        loop {
            assert_ne!(input.read_line(&mut line).unwrap(), 0, "{line}");
            if let Some((_, tail)) = line.split_once(&prefix) {
                server.1 = tail.split_whitespace().next().unwrap().to_owned();
                return server;
            }
        }
    }
    pub fn addr(&self) -> &str {
        &self.1
    }
    pub fn post(&self, path: &str, req: &Value) -> String {
        let response = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--fail-with-body",
                "--max-time",
                "240",
                "--noproxy",
                "*",
                "--json",
                &req.to_string(),
                &format!("http://{}{path}", self.addr()),
            ])
            .output()
            .unwrap();
        let body = String::from_utf8(response.stdout).unwrap();
        assert!(
            response.status.success(),
            "{body} {}",
            String::from_utf8_lossy(&response.stderr)
        );
        body
    }
    pub fn chat(&self, req: &Value) -> Value {
        serde_json::from_str(&self.post("/v1/chat/completions", req)).unwrap()
    }
}
