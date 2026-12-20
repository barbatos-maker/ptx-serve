use super::*;
use serde::{
    Deserialize,
    de::{self, MapAccess, Visitor},
};
use std::{collections::BTreeSet, fmt, io::Read};

const MAX_HEADER: usize = 100_000_000;

#[derive(Deserialize)]
struct Index {
    weight_map: StringMap,
}

// The shard index and __metadata__ both require unique string keys and values
// of type string. Reject duplicate keys before the map can overwrite them.
struct StringMap(HashMap<String, String>);

impl<'de> Deserialize<'de> for StringMap {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        struct Strings;
        impl<'de> Visitor<'de> for Strings {
            type Value = StringMap;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string-to-string map")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut entries = HashMap::new();
                while let Some((key, value)) = map.next_entry::<String, String>()? {
                    if entries.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate string key"));
                    }
                }
                Ok(StringMap(entries))
            }
        }
        de.deserialize_map(Strings)
    }
}

pub(super) fn index(path: &Path) -> Result<Source> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_HEADER as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_HEADER {
        return Err(invalid("index too large"));
    }
    let Index {
        weight_map: StringMap(weight_map),
    } = serde_json::from_slice(&bytes)?;
    let mut paths = BTreeSet::new();
    for file in weight_map.values() {
        if !file.ends_with(".safetensors") || Path::new(file).file_name() != Some(file.as_ref()) {
            return Err(invalid("index shard must be a local filename"));
        }
        paths.insert(path.with_file_name(file));
    }
    if paths.is_empty() {
        return Err(invalid("empty index"));
    }
    Ok(Source {
        format: Format::Safetensors,
        paths: paths.into_iter().collect(),
        index: Some(weight_map),
    })
}

#[derive(Deserialize)]
struct Descriptor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [usize; 2],
}

// Preserve duplicate tensor names until Checkpoint can reject them. Decoding
// directly into a JSON object here would silently keep only the last value.
struct Tensors;
impl<'de> Visitor<'de> for Tensors {
    type Value = (Vec<(String, Descriptor)>, BTreeMap<String, Metadata>);
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a tensor map")
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut tensors = Vec::new();
        let mut metadata = None;
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                if metadata.is_some() {
                    return Err(de::Error::duplicate_field("__metadata__"));
                }
                let StringMap(values) = map.next_value()?;
                metadata = Some(
                    values
                        .into_iter()
                        .map(|(k, v)| (k, Metadata::Text(v)))
                        .collect(),
                );
            } else {
                tensors.push((name, map.next_value()?));
            }
        }
        Ok((tensors, metadata.unwrap_or_default()))
    }
}

pub(super) fn parse(bytes: &[u8], shard: usize) -> Result<Header> {
    let len = usize::from_le_bytes(
        bytes
            .get(..8)
            .ok_or_else(|| invalid("short length"))?
            .try_into()
            .unwrap(),
    );
    if len > MAX_HEADER || bytes.get(8) != Some(&b'{') {
        return Err(invalid("bad safetensors header"));
    }
    let data_offset = 8 + len;
    let mut json = serde_json::Deserializer::from_slice(
        bytes
            .get(8..data_offset)
            .ok_or_else(|| invalid("truncated JSON"))?,
    );
    let (descriptors, metadata) = serde::Deserializer::deserialize_map(&mut json, Tensors)?;
    json.end()?;
    let mut tensors = Vec::with_capacity(descriptors.len());
    for (
        name,
        Descriptor {
            dtype,
            shape,
            data_offsets: [start, end],
        },
    ) in descriptors
    {
        let bits = match dtype.as_str() {
            "F64" | "I64" | "U64" => 64,
            "F32" | "I32" | "U32" => 32,
            "BF16" | "F16" | "I16" | "U16" => 16,
            "F8_E4M3" | "F8_E4M3FN" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 8,
            "F6_E2M3" | "F6_E3M2" => 6,
            "F4" | "F4_E2M1" | "I4" | "U4" => 4,
            _ => return Err(invalid(format!("unknown safetensors dtype {dtype}"))),
        };
        let size = shape
            .iter()
            .try_fold(bits as u64, |n, d| n.checked_mul(*d))
            .ok_or_else(overflow)?;
        if !size.is_multiple_of(8) || end.checked_sub(start) != Some((size / 8) as usize) {
            return Err(invalid(format!("shape or offsets disagree for {name}")));
        }
        let offset = data_offset.checked_add(start).ok_or_else(overflow)?;
        tensors.push((
            name,
            TensorInfo {
                dtype,
                shape,
                shard,
                offset,
                bytes: end - start,
            },
        ));
    }
    Ok(Header {
        metadata,
        tensors,
        data_offset,
    })
}
