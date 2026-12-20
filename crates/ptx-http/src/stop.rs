use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSequences {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequences {
    pub fn as_slice(&self) -> &[String] {
        match self {
            Self::Single(s) => std::slice::from_ref(s),
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug)]
struct Pattern {
    bytes: Vec<u8>,
    fallback: Vec<usize>,
    matched: usize,
}
impl Pattern {
    fn new(text: &str) -> Self {
        let bytes = text.as_bytes().to_vec();
        let mut fallback = vec![0; bytes.len()];
        for i in 1..bytes.len() {
            let mut j = fallback[i - 1];
            while j > 0 && bytes[j] != bytes[i] {
                j = fallback[j - 1]
            }
            fallback[i] = j + usize::from(bytes[j] == bytes[i]);
        }
        Self {
            bytes,
            fallback,
            matched: 0,
        }
    }

    fn step(&mut self, byte: u8) -> bool {
        while self.matched > 0 && self.bytes[self.matched] != byte {
            self.matched = self.fallback[self.matched - 1];
        }
        self.matched += usize::from(self.bytes[self.matched] == byte);
        self.matched == self.bytes.len()
    }
}

/// KMP states carry across token and transport boundaries. At most the
/// longest possible stop prefix is withheld. Earliest completed match wins,
/// with longest match breaking ties ending at the same byte.
#[derive(Debug, Default)]
pub struct StopSequenceMatcher {
    patterns: Vec<Pattern>,
    pending: String,
    stopped: bool,
}
impl StopSequenceMatcher {
    pub fn new(stops: &[String]) -> Self {
        Self {
            patterns: stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| Pattern::new(s))
                .collect(),
            ..Default::default()
        }
    }
    pub fn matched(&self) -> bool {
        self.stopped
    }
    pub fn push(&mut self, chunk: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.patterns.is_empty() {
            return chunk.to_owned();
        }
        let old = self.pending.len();
        self.pending.push_str(chunk);
        let mut hold = 0;
        for (i, b) in chunk.bytes().enumerate() {
            hold = 0;
            let mut stop = 0;
            for p in &mut self.patterns {
                if p.step(b) {
                    stop = stop.max(p.matched)
                }
                hold = hold.max(p.matched);
            }
            if stop > 0 {
                self.stopped = true;
                self.pending.truncate(old + i + 1 - stop);
                return std::mem::take(&mut self.pending);
            }
        }
        if chunk.is_empty() || hold == self.pending.len() {
            return String::new();
        }
        let split = self.pending.len() - hold;
        let rest = self.pending.split_off(split);
        std::mem::replace(&mut self.pending, rest)
    }
    pub fn finish(&mut self) -> String {
        for p in &mut self.patterns {
            p.matched = 0
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_boundary_and_overlapping_suffix() {
        for s in ["xxababaSTOPignore", "xxababaST💡OPignore"] {
            let stops = vec![
                "abaSTOP".into(),
                "abaST💡OP".into(),
                "STOP".into(),
                "else".into(),
            ];
            for i in s.char_indices().map(|(i, _)| i) {
                for j in s.char_indices().map(|(j, _)| j).filter(|&j| j >= i) {
                    let mut m = StopSequenceMatcher::new(&stops);
                    let text = m.push(&s[..i]) + &m.push(&s[i..j]) + &m.push(&s[j..]) + &m.finish();
                    assert_eq!(text, "xxab");
                    assert!(m.matched());
                    assert_eq!(m.push("more"), "");
                }
            }
        }
    }
    #[test]
    fn incomplete_and_mismatch() {
        let mut m = StopSequenceMatcher::new(&["END".into(), "ND!".into()]);
        assert_eq!(m.push("hello EN"), "hello ");
        assert_eq!(m.push(""), "");
        assert_eq!(m.push("N"), "EN");
        assert_eq!(m.push("D"), "");
        assert_eq!(m.finish(), "ND");
        assert_eq!(m.finish(), "");
        assert!(!m.matched());
    }
}
