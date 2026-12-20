use crate::{Error, Result, tokens::*};
use aho_corasick::{AhoCorasick, MatchKind};
use base64::{Engine, engine::general_purpose::STANDARD};
use regex::Regex;
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::Path,
    sync::Arc,
};

#[derive(Deserialize)]
struct Checkpoint {
    model: Model,
    added_tokens: Vec<AddedToken>,
    pre_tokenizer: serde_json::Value,
    normalizer: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Model {
    r#type: String,
    ignore_merges: bool,
    byte_fallback: bool,
    dropout: Option<f64>,
    unk_token: Option<String>,
    vocab: HashMap<String, u32>,
    merges: Vec<[String; 2]>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
}

pub(crate) fn invalid(reason: impl Into<String>) -> Error {
    Error::Tokenizer(reason.into())
}

// Invert GPT-2 bytes_to_unicode once, so input and output can stay in UTF-8 bytes.
pub(crate) fn byte_map() -> [Option<u8>; 324] {
    let mut table = [None; 324];
    let mut next = 256;
    for b in 0..=255u8 {
        let codepoint = match b {
            33..=126 | 161..=172 | 174..=255 => b as usize,
            _ => {
                next += 1;
                next - 1
            }
        };
        table[codepoint] = Some(b);
    }
    table
}

type Pair = (u32, u32);

/// Immutable, reusable across requests. Only the ordinary vocabulary is
/// searchable during encoding, including when a literal marker occurs in text.
pub struct InklingTokenizer(Bpe);

type Vocab = HashMap<Arc<[u8]>, u32>;
type Merges = HashMap<Pair, (usize, u32)>;

pub(crate) struct Bpe {
    split: Regex,
    vocab: Vocab,
    pieces: Vec<Arc<[u8]>>,
    singles: [u32; 256],
    merges: Option<Merges>,
    specials: AhoCorasick,
    special_ids: std::ops::Range<u32>,
    group_digits: bool,
}

impl Bpe {
    /// HF Split + ByteLevel checkpoints share the byte alphabet and pair
    /// ranking, but have distinct vocabulary bounds and control spellings.
    pub(crate) fn load_byte_level<S: AsRef<str>>(
        path: &Path,
        base: u32,
        merge_count: usize,
        specials: impl ExactSizeIterator<Item = (u32, S)>,
    ) -> Result<Self> {
        let bytes = fs::read(if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_owned()
        })?;
        let checkpoint: Checkpoint = serde_json::from_slice(&bytes)?;
        drop(bytes);
        let model = checkpoint.model;
        let pre = &checkpoint.pre_tokenizer["pretokenizers"];
        if model.r#type != "BPE"
            || !model.ignore_merges
            || model.byte_fallback
            || model.dropout.is_some()
            || model.unk_token.is_some()
            || checkpoint.normalizer.is_some()
            || model.vocab.len() != base as usize
            || model.merges.len() != merge_count
            || checkpoint.pre_tokenizer["type"] != "Sequence"
            || pre.as_array().map(Vec::len) != Some(2)
            || pre[0]["type"] != "Split"
            || pre[0]["behavior"] != "Isolated"
            || pre[0]["invert"] != false
            || pre[1]["type"] != "ByteLevel"
            || pre[1]["use_regex"] != false
            || pre[1]["add_prefix_space"] != false
        {
            return Err(invalid("unexpected Split + ByteLevel BPE configuration"));
        }

        // The Rust regex engine is linear-time and has no lookaround. Lower
        // just the final \s+(?!\S)|\s+ to a greedy run and apply its one
        // character backtrack in encode_into. All earlier alternatives,
        // Unicode classes and local case flags come from the checkpoint.
        let pattern = pre[0]["pattern"]["Regex"]
            .as_str()
            .and_then(|p| p.strip_suffix(r"|\s+(?!\S)|\s+"))
            .ok_or_else(|| invalid("unexpected Split pattern"))?;
        let pattern = format!(r"{pattern}|\s+");

        let table = byte_map();
        let mut pieces = vec![Arc::<[u8]>::default(); base as usize];
        for (symbol, &id) in &model.vocab {
            let bytes: Arc<[u8]> = symbol
                .chars()
                .map(|c| {
                    table
                        .get(c as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| invalid("non-ByteLevel symbol"))
                })
                .collect::<Result<_>>()?;
            let piece = pieces
                .get_mut(id as usize)
                .ok_or_else(|| invalid("ordinary ID out of bounds"))?;
            if !piece.is_empty() || bytes.is_empty() {
                return Err(invalid("duplicate ID or empty piece"));
            }
            *piece = bytes;
        }
        if checkpoint.added_tokens.len() != specials.len() {
            return Err(invalid("wrong special token count"));
        }
        let special_ids = base..base + specials.len() as u32;
        for (token, (id, literal)) in checkpoint.added_tokens.iter().zip(specials) {
            let literal = literal.as_ref();
            if !token.special
                || token.single_word
                || token.lstrip
                || token.rstrip
                || token.normalized
                || token.id != id
                || token.content != literal
            {
                return Err(invalid(format!("expected {literal} at {id}")));
            }
            pieces.push(Arc::from(literal.as_bytes()));
        }

        let lookup = |s: &str| {
            model
                .vocab
                .get(s)
                .copied()
                .ok_or_else(|| invalid(format!("missing merge symbol {s:?}")))
        };
        let mut merges = HashMap::with_capacity(model.merges.len());
        for (rank, [mut left, right]) in model.merges.into_iter().enumerate() {
            let pair = (lookup(&left)?, lookup(&right)?);
            left.push_str(&right);
            if merges.insert(pair, (rank, lookup(&left)?)).is_some() {
                return Err(invalid("duplicate merge"));
            }
        }
        drop(model.vocab);
        Self::new(&pattern, pieces, special_ids, Some(merges), false)
    }
}

impl InklingTokenizer {
    /// Accept either the model directory or its tokenizer.json.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Bpe::load_byte_level(
            path.as_ref(),
            TEXT_VOCAB_SIZE,
            424413,
            SPECIAL_TOKENS.into_iter(),
        )
        .map(Self)
    }

    /// Check every row, including the special spellings, in tiktoken/tokenizer.model.
    pub fn verify_tiktoken(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut lines = BufReader::new(File::open(path)?).lines();
        for (id, piece) in self.0.pieces.iter().enumerate() {
            let mismatch = || invalid(format!("tiktoken mismatch at ID {id}"));
            let line = lines.next().transpose()?.ok_or_else(mismatch)?;
            let (data, rank) = line.split_once(' ').ok_or_else(mismatch)?;
            if rank.parse::<usize>().ok() != Some(id)
                || STANDARD.decode(data).map_err(|_| mismatch())? != piece.as_ref()
            {
                return Err(mismatch());
            }
        }
        if lines.next().transpose()?.is_some() {
            return Err(invalid("extra tiktoken rows"));
        }
        Ok(())
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_into(text, &mut ids);
        ids
    }

    pub fn encode_into(&self, text: &str, ids: &mut Vec<u32>) {
        self.0.encode_into(text, false, ids);
    }

    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.0.token_bytes(id)
    }

    pub fn decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        StreamDecoder::new(self, skip_special_tokens)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.0.decode(ids, skip_special_tokens)
    }
}

impl Bpe {
    pub(crate) fn new(
        pattern: &str,
        pieces: Vec<Arc<[u8]>>,
        special_ids: std::ops::Range<u32>,
        merges: Option<Merges>,
        group_digits: bool,
    ) -> Result<Self> {
        let split = Regex::new(pattern).map_err(|e| invalid(e.to_string()))?;
        if split.is_match("") {
            return Err(invalid("empty Split match"));
        }
        let mut vocab = HashMap::with_capacity(pieces.len());
        for (id, piece) in pieces.iter().enumerate() {
            if piece.is_empty()
                || (!special_ids.contains(&(id as u32))
                    && vocab.insert(piece.clone(), id as u32).is_some())
            {
                return Err(invalid(format!(
                    "empty or duplicate vocabulary entry at {id}"
                )));
            }
        }
        let mut singles = [0; 256];
        for b in 0..=255u8 {
            singles[b as usize] = *vocab
                .get([b].as_slice())
                .ok_or_else(|| invalid("missing single byte"))?;
        }
        let specials = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(special_ids.clone().map(|id| pieces[id as usize].as_ref()))
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            split,
            pieces,
            special_ids,
            vocab,
            singles,
            merges,
            specials,
            group_digits,
        })
    }

    pub(crate) fn encode_into(&self, text: &str, parse_special: bool, ids: &mut Vec<u32>) {
        let mut scratch = Scratch::default();
        let mut start = 0;
        if parse_special {
            for m in self.specials.find_iter(text) {
                self.ordinary(&text[start..m.start()], ids, &mut scratch);
                ids.push(self.special_ids.start + m.pattern().as_u32());
                start = m.end();
            }
        }
        self.ordinary(&text[start..], ids, &mut scratch);
    }

    fn ordinary(&self, mut text: &str, ids: &mut Vec<u32>, scratch: &mut Scratch) {
        while let Some(m) = self.split.find(text) {
            if m.start() != 0 {
                self.encode_piece(&text.as_bytes()[..m.start()], ids, scratch);
            }
            let piece = m.as_str();
            let mut end = m.end();
            // A run before non-space leaves its last scalar for the next
            // piece. A single whitespace falls through to the last \s+.
            // The higher-priority newline branch always keeps its CR/LF.
            if end < text.len()
                && piece.ends_with(char::is_whitespace)
                && !piece.ends_with(['\n', '\r'])
                && let Some((last, _)) = piece.char_indices().next_back()
                && last > 0
            {
                end = m.start() + last;
            }
            // Tekken-num3 matches an entire numeric run, then splits into
            // groups of three Unicode numbers counted from the right.
            if self.group_digits && piece.starts_with(char::is_numeric) {
                let mut left = piece;
                let mut width = (piece.chars().count() - 1) % 3 + 1;
                while !left.is_empty() {
                    let end = left
                        .char_indices()
                        .nth(width)
                        .map_or(left.len(), |(i, _)| i);
                    self.encode_piece(&left.as_bytes()[..end], ids, scratch);
                    left = &left[end..];
                    width = 3;
                }
            } else {
                self.encode_piece(&text.as_bytes()[m.start()..end], ids, scratch);
            }
            text = &text[end..];
        }
        if !text.is_empty() {
            self.encode_piece(text.as_bytes(), ids, scratch);
        }
    }

    fn encode_piece(&self, bytes: &[u8], ids: &mut Vec<u32>, scratch: &mut Scratch) {
        if let Some(&id) = self.vocab.get(bytes) {
            ids.push(id);
            return;
        }
        // Positions never move. A heap entry goes stale only if one of
        // its endpoints has been consumed or grown into another symbol.
        scratch.nodes.clear();
        scratch
            .nodes
            .extend(bytes.iter().enumerate().map(|(i, &byte)| Node {
                id: self.singles[byte as usize],
                prev: i.wrapping_sub(1),
                next: i + 1,
            }));
        for i in 0..bytes.len() - 1 {
            scratch.queue(i, self, bytes);
        }
        while let Some(Reverse((_, i, left, right, joined))) = scratch.heap.pop() {
            let j = scratch.nodes[i].next;
            if scratch.nodes[i].id != left || scratch.nodes.get(j).map(|n| n.id) != Some(right) {
                continue;
            }
            let prev = scratch.nodes[i].prev;
            let next = scratch.nodes[j].next;
            scratch.nodes[i].id = joined;
            scratch.nodes[i].next = next;
            scratch.nodes[j].id = u32::MAX;
            if next < bytes.len() {
                scratch.nodes[next].prev = i;
                scratch.queue(i, self, bytes);
            }
            if prev != usize::MAX {
                scratch.queue(prev, self, bytes);
            }
        }
        ids.extend(
            scratch
                .nodes
                .iter()
                .filter(|n| n.id != u32::MAX)
                .map(|n| n.id),
        );
    }

    pub(crate) fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id as usize)
            .map(AsRef::as_ref)
            .ok_or(Error::TokenId(id))
    }

    pub(crate) fn decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            skip_special_tokens,
            utf8: Utf8::default(),
        }
    }

    pub(crate) fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut decoder = self.decoder(skip_special_tokens);
        let mut out = String::with_capacity(ids.len() * 3);
        for &id in ids {
            decoder.push_into(id, &mut out)?;
        }
        decoder.finish_into(&mut out);
        Ok(out)
    }
}

struct Node {
    id: u32,
    prev: usize,
    next: usize,
}

// Lexicographic ordering gives minimum merge rank, then leftmost position.
type Candidate = Reverse<(usize, usize, u32, u32, u32)>;

#[derive(Default)]
struct Scratch {
    nodes: Vec<Node>,
    heap: BinaryHeap<Candidate>,
}

impl Scratch {
    fn queue(&mut self, i: usize, bpe: &Bpe, bytes: &[u8]) {
        let left = self.nodes[i].id;
        let right = self.nodes[self.nodes[i].next].id;
        // tiktoken ranks the concatenated bytes. The other families
        // have an explicit, ordered table of pairs, independent of token ID.
        let candidate = match &bpe.merges {
            Some(merges) => merges.get(&(left, right)).copied(),
            None => {
                let end = self.nodes[self.nodes[i].next].next;
                bpe.vocab.get(&bytes[i..end]).map(|&id| (id as usize, id))
            }
        };
        if let Some((rank, joined)) = candidate {
            self.heap.push(Reverse((rank, i, left, right, joined)));
        }
    }
}

/// Incremental lossy UTF-8. Skipped controls do not interrupt an unfinished
/// scalar. HF DecodeStream also defers its token's valid prefix until then.
pub struct StreamDecoder<'a> {
    tokenizer: &'a Bpe,
    skip_special_tokens: bool,
    utf8: Utf8,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tokenizer: &'a InklingTokenizer, skip_special_tokens: bool) -> Self {
        tokenizer.0.decoder(skip_special_tokens)
    }

    pub(crate) fn whole_tokens(mut self) -> Self {
        self.utf8 = Utf8::whole_tokens();
        self
    }

    pub fn push(&mut self, id: u32) -> Result<String> {
        let mut out = String::new();
        self.push_into(id, &mut out)?;
        Ok(out)
    }

    /// Append to a caller-owned buffer to avoid per-token allocations.
    pub fn push_into(&mut self, id: u32, out: &mut String) -> Result<()> {
        let piece = self.tokenizer.token_bytes(id)?;
        if self.skip_special_tokens && self.tokenizer.special_ids.contains(&id) {
            return Ok(());
        }
        self.utf8.push_into(piece, out);
        Ok(())
    }

    fn finish_into(&mut self, out: &mut String) {
        self.utf8.finish_into(out);
    }

    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }
}

#[derive(Default)]
pub(crate) struct Utf8 {
    pending: Vec<u8>,
    whole_tokens: bool,
}

impl Utf8 {
    pub(crate) fn whole_tokens() -> Self {
        Self {
            pending: Vec::new(),
            whole_tokens: true,
        }
    }

    pub(crate) fn push_into(&mut self, piece: &[u8], out: &mut String) {
        if self.pending.is_empty()
            && let Ok(s) = str::from_utf8(piece)
        {
            out.push_str(s);
            return;
        }
        self.pending.extend_from_slice(piece);
        let mut rest = self.pending.as_slice();
        while !rest.is_empty() {
            match str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    rest = &[];
                }
                Err(err) => {
                    if self.whole_tokens && err.error_len().is_none() {
                        break;
                    }
                    let (valid, tail) = rest.split_at(err.valid_up_to());
                    out.push_str(str::from_utf8(valid).expect("valid UTF-8 prefix"));
                    rest = tail;
                    let Some(len) = err.error_len() else { break };
                    out.push(char::REPLACEMENT_CHARACTER);
                    rest = &rest[len..];
                }
            }
        }
        self.pending.drain(..self.pending.len() - rest.len());
    }

    fn finish_into(&mut self, out: &mut String) {
        if !self.pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending));
            self.pending.clear();
        }
    }

    pub(crate) fn finish(&mut self) -> String {
        let mut out = String::new();
        self.finish_into(&mut out);
        out
    }
}
