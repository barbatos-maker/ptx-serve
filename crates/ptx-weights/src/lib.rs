//! Read-only checkpoint views. The backing files must remain immutable while mapped.
//! Header discovery never fetches tensor contents. Use load_anonymous_ram for
//! CPU-resident weights on ZFS, with a caller-supplied byte budget.
mod detect;
pub use detect::*;
mod gguf;
mod safetensors;

use memmap2::{Mmap, MmapMut, UncheckedAdvice};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io,
    ops::Range,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};
use thiserror::Error;

pub use gguf::{GgmlType, Metadata};
type Result<T> = std::result::Result<T, WeightError>;

#[derive(Debug, Error)]
pub enum WeightError {
    #[error("{0}")]
    Io(#[from] io::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid checkpoint: {0}")]
    Invalid(String),
    #[error("tensor not found: {0}")]
    Missing(String),
    #[error("requested {requested} bytes of anonymous RAM, limit {limit}")]
    Budget { requested: usize, limit: usize },
    #[error("{path}: {source}")]
    Shard {
        path: PathBuf,
        source: Box<WeightError>,
    },
}

fn invalid(message: impl Into<String>) -> WeightError {
    WeightError::Invalid(message.into())
}
fn overflow() -> WeightError {
    invalid("size or offset overflow")
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
pub enum Format {
    Safetensors,
    GgufV3,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub dtype: String,
    /// Native file order. GGUF dimension zero is the contiguous row width.
    pub shape: Vec<u64>,
    pub shard: usize,
    /// Absolute byte offset in the shard.
    pub offset: usize,
    pub bytes: usize,
}

impl TensorInfo {
    fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.bytes
    }
}

#[derive(Debug, Serialize)]
pub struct ShardInfo {
    pub path: PathBuf,
    pub tensors: usize,
    pub file_bytes: usize,
    pub data_offset: usize,
    /// Safetensors values that differ from the first shard declaring that key.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata_overrides: BTreeMap<String, Metadata>,
}

struct Shard {
    info: ShardInfo,
    file: File,
    map: Mmap,
}

struct Header {
    metadata: BTreeMap<String, Metadata>,
    tensors: Vec<(String, TensorInfo)>,
    data_offset: usize,
}

impl Header {
    fn validate(&mut self, len: usize, format: Format) -> Result<()> {
        self.tensors
            .sort_unstable_by_key(|(_, t)| (t.offset, t.bytes));
        let mut end = self.data_offset;
        if end > len {
            return Err(invalid("truncated header"));
        }
        for (name, t) in &self.tensors {
            if t.offset < end || (format == Format::Safetensors && t.offset != end) {
                return Err(invalid(format!("overlap or hole at {name}")));
            }
            end = t.offset.checked_add(t.bytes).ok_or_else(overflow)?;
            if end > len {
                return Err(invalid(format!("truncated tensor {name}")));
            }
        }
        if format == Format::Safetensors && end != len {
            return Err(invalid("unindexed safetensors payload"));
        }
        Ok(())
    }
}

pub struct Checkpoint {
    format: Format,
    shards: Vec<Shard>,
    tensors: HashMap<String, TensorInfo>,
    metadata: BTreeMap<String, Metadata>,
}

impl Checkpoint {
    /// Accepts a single file, any numbered part, a model index or a directory.
    /// Publish new checkpoints by atomic rename, never by truncating live files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let source = Source::discover(path.as_ref())?;
        let mut result = Self {
            format: source.format,
            shards: Vec::new(),
            tensors: HashMap::new(),
            metadata: BTreeMap::new(),
        };
        let count = source.paths.len();
        let mut expected_total = None;
        for (i, path) in source.paths.into_iter().enumerate() {
            let load = || -> Result<_> {
                let file = File::open(&path)?;
                // SAFETY: the model store publishes immutable files. No mutable
                // mapping is exposed, and borrowed slices cannot outlive the map.
                let map = unsafe { Mmap::map(&file)? };
                let mut header = match source.format {
                    Format::Safetensors => safetensors::parse(&map, i)?,
                    Format::GgufV3 => gguf::parse(&map, i, count)?,
                };
                header.validate(map.len(), source.format)?;
                Ok((file, map, header))
            };
            let (file, map, header) = load().map_err(|err| WeightError::Shard {
                path: path.clone(),
                source: Box::new(err),
            })?;
            let mut metadata_overrides = BTreeMap::new();
            if source.format == Format::GgufV3 {
                if let Some(total) = header.metadata.get("split.tensors.count") {
                    let total = total
                        .as_u64()
                        .ok_or_else(|| invalid("bad split.tensors.count"))?;
                    if expected_total.replace(total).is_some_and(|n| n != total) {
                        return Err(invalid("inconsistent GGUF split totals"));
                    }
                }
                if i == 0 {
                    result.metadata = header.metadata;
                }
            } else {
                // Some exporters only write __metadata__ in later shards.
                for (key, value) in header.metadata {
                    if let Some(first) = result.metadata.get(&key) {
                        if first != &value {
                            metadata_overrides.insert(key, value);
                        }
                    } else {
                        result.metadata.insert(key, value);
                    }
                }
            }
            let info = ShardInfo {
                path,
                file_bytes: map.len(),
                tensors: header.tensors.len(),
                data_offset: header.data_offset,
                metadata_overrides,
            };
            for (name, tensor) in header.tensors {
                if let Some(index) = &source.index
                    && index.get(&name).map(std::ffi::OsStr::new) != info.path.file_name()
                {
                    return Err(invalid(format!(
                        "wrong shard or missing index entry for {name}"
                    )));
                }
                match result.tensors.entry(name) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(tensor);
                    }
                    std::collections::hash_map::Entry::Occupied(slot) => {
                        return Err(invalid(format!("duplicate tensor {}", slot.key())));
                    }
                }
            }
            result.shards.push(Shard { info, file, map });
        }
        if expected_total.is_some_and(|n| n != result.tensors.len() as u64)
            || source
                .index
                .is_some_and(|i| i.len() != result.tensors.len())
        {
            return Err(invalid("tensor count disagrees with index"));
        }
        Ok(result)
    }
    pub fn format(&self) -> Format {
        self.format
    }
    pub fn shards(&self) -> impl ExactSizeIterator<Item = &ShardInfo> {
        self.shards.iter().map(|s| &s.info)
    }
    pub fn tensors(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }
    /// GGUF metadata comes from the first part. For Safetensors this returns
    /// the first declared value per key, with any variations in ShardInfo.
    pub fn metadata(&self) -> &BTreeMap<String, Metadata> {
        &self.metadata
    }
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| WeightError::Missing(name.into()))
    }
    pub fn data(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensor(name)?;
        Ok(&self.shards[t.shard].map[t.range()])
    }
    /// Drop PLE pages from this process's RSS. Refaults read the original file.
    pub fn madvise_dontneed(&mut self, name: &str) -> Result<()> {
        let t = self.tensor(name)?;
        if t.bytes != 0 {
            // SAFETY: exclusive access rules out outstanding slices across
            // page-rounded DONTNEED. This is an immutable file-backed mapping.
            unsafe {
                self.shards[t.shard].map.unchecked_advise_range(
                    UncheckedAdvice::DontNeed,
                    t.offset,
                    t.bytes,
                )?;
            }
        }
        Ok(())
    }

    /// Batch selected tensors into one anonymous allocation. Read adjacent
    /// tensors together in disk order, directly from the original descriptors.
    pub fn load_anonymous_ram(&self, names: &[&str], max_bytes: usize) -> Result<AnonymousWeights> {
        let mut selected = Vec::with_capacity(names.len());
        for &name in names {
            selected.push((name, self.tensor(name)?));
        }
        selected.sort_unstable_by_key(|(_, t)| (t.shard, t.offset, t.bytes));
        let mut ranges = HashMap::with_capacity(names.len());
        let mut runs: Vec<(usize, usize, Range<usize>)> = Vec::new();
        let mut size = 0usize;
        for (name, t) in selected {
            let range = size..size.checked_add(t.bytes).ok_or_else(overflow)?;
            size = range.end;
            if ranges.insert(name.to_owned(), range.clone()).is_some() {
                return Err(invalid(format!("duplicate RAM request: {name}")));
            }
            if let Some((shard, start, span)) = runs.last_mut()
                && *shard == t.shard
                && *start + span.len() == t.offset
            {
                span.end = range.end;
            } else {
                runs.push((t.shard, t.offset, range));
            }
        }
        if size > max_bytes {
            return Err(WeightError::Budget {
                requested: size,
                limit: max_bytes,
            });
        }
        let mut ram = MmapMut::map_anon(size)?;
        for (shard, offset, range) in runs {
            self.shards[shard]
                .file
                .read_exact_at(&mut ram[range], offset as u64)?;
        }
        Ok(AnonymousWeights {
            ram: ram.make_read_only()?,
            ranges,
        })
    }
}

pub struct AnonymousWeights {
    ram: Mmap,
    ranges: HashMap<String, Range<usize>>,
}
impl AnonymousWeights {
    pub fn data(&self, name: &str) -> Option<&[u8]> {
        self.ranges.get(name).map(|r| &self.ram[r.clone()])
    }
    pub fn bytes(&self) -> usize {
        self.ram.len()
    }
}

struct Source {
    format: Format,
    paths: Vec<PathBuf>,
    index: Option<HashMap<String, String>>,
}

impl Source {
    fn discover(path: &Path) -> Result<Self> {
        if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            if index.try_exists()? {
                return safetensors::index(&index);
            }
            let mut files = Vec::new();
            for item in fs::read_dir(path)? {
                let file = item?.path();
                if matches!(
                    file.extension().and_then(|e| e.to_str()),
                    Some("gguf" | "safetensors")
                ) && file.is_file()
                {
                    files.push(file);
                }
            }
            files.sort();
            let first = files
                .first()
                .ok_or_else(|| invalid("no checkpoint files"))?;
            let source = Self::discover(first)?;
            if source.paths != files {
                return Err(invalid("incomplete or ambiguous model directory"));
            }
            return Ok(source);
        }
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("invalid filename"))?;
        if filename.ends_with(".safetensors.index.json") {
            return safetensors::index(path);
        }
        let (stem, ext) = filename
            .rsplit_once('.')
            .ok_or_else(|| invalid("no extension"))?;
        let format = match ext {
            "gguf" => Format::GgufV3,
            "safetensors" => Format::Safetensors,
            _ => return Err(invalid("expected GGUF or safetensors")),
        };
        let paths = if let Some((left, count)) = stem.rsplit_once("-of-")
            && let Some((prefix, part)) = left.rsplit_once('-')
            && count.len() == 5
            && part.len() == 5
            && count
                .bytes()
                .chain(part.bytes())
                .all(|b| b.is_ascii_digit())
        {
            let count = count.parse::<usize>().unwrap();
            let part = part.parse::<usize>().unwrap();
            if !(1..=count).contains(&part) {
                return Err(invalid("bad split number"));
            }
            (1..=count)
                .map(|n| path.with_file_name(format!("{prefix}-{n:05}-of-{count:05}.{ext}")))
                .collect()
        } else {
            vec![path.to_owned()]
        };
        Ok(Self {
            format,
            paths,
            index: None,
        })
    }
}
