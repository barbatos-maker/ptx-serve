use ptx_fsm::MemoryUsage;
use futures_util::future::BoxFuture;
use std::{fs, time::Duration};
use tokio::{process::Command, time::timeout};

pub trait Telemetry: Send + Sync + 'static {
    /// Return a fresh sample for both physical GPUs and the entire CT.
    fn measure(&self) -> BoxFuture<'_, Result<MemoryUsage, String>>;
}

pub struct Ct211Telemetry;

impl Telemetry for Ct211Telemetry {
    fn measure(&self) -> BoxFuture<'_, Result<MemoryUsage, String>> {
        Box::pin(async {
            // Query device-wide allocation, including other processes. The root
            // of CT211's cgroup namespace includes every service in the CT.
            let output = timeout(
                Duration::from_secs(3),
                Command::new("/usr/bin/nvidia-smi")
                    .args([
                        "--query-gpu=index,memory.used",
                        "--format=csv,noheader,nounits",
                    ])
                    .kill_on_drop(true)
                    .output(),
            )
            .await
            .map_err(|_| "GPU telemetry timed out".to_string())?
            .map_err(|e| format!("GPU telemetry failed: {e}"))?;
            if !output.status.success() {
                return Err(format!("GPU query failed: {}", output.status));
            }
            let csv = std::str::from_utf8(&output.stdout).map_err(|_| "invalid GPU output")?;
            let bytes = fs::read_to_string("/sys/fs/cgroup/memory.current")
                .map_err(|e| format!("cannot read CT memory: {e}"))?;
            parse(csv, &bytes)
        })
    }
}

fn parse(csv: &str, ram: &str) -> Result<MemoryUsage, String> {
    let mut gpus = [None, None];
    for line in csv.lines() {
        let (index, value) = line.split_once(',').ok_or("malformed GPU row")?;
        let i: usize = index.trim().parse().map_err(|_| "bad GPU index")?;
        let slot = gpus.get_mut(i).ok_or("unexpected GPU index")?;
        if slot.is_some() {
            return Err("duplicate GPU index".into());
        }
        *slot = Some(
            value
                .trim()
                .parse::<u64>()
                .map_err(|_| "GPU usage unavailable")?,
        );
    }
    let [Some(a), Some(b)] = gpus else {
        return Err("expected two GPU measurements".into());
    };
    let bytes = ram
        .trim()
        .parse::<u64>()
        .map_err(|_| "invalid cgroup memory.current")?;
    Ok(MemoryUsage {
        vram_mib_per_gpu: [a, b],
        ct211_ram_mib: bytes.div_ceil(1024 * 1024),
    })
}

pub(crate) fn process_rss_mib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let rss = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?;
    Some(
        rss.split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .div_ceil(1024),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_sampling_and_round_up() {
        let usage = parse("1, 17\n0, 910\n", "1048577\n").unwrap();
        assert_eq!(usage.vram_mib_per_gpu, [910, 17]);
        assert_eq!(usage.ct211_ram_mib, 2);
        for csv in [
            "",
            "0, 3",
            "0, 2\n0, 9",
            "0, 2\n1, N/A",
            "0, 2\n2, 9",
            "0, -1\n1, 2",
        ] {
            assert!(parse(csv, "0").is_err());
        }
        assert!(parse("0, 1\n1, 1", "max").is_err());
    }
}
