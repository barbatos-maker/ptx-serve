use super::*;

/// GGML's type id, logical elements per block and stored bytes including scales.
/// Keep the wire ids separate from the engine ABI's dtype constants.
macro_rules! ggml_types {
    ($($id:literal => $name:ident ($block:literal, $bytes:literal)),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Debug,Clone,Copy,PartialEq,Eq)]
        #[repr(u32)]
        pub enum GgmlType { $($name=$id),+ }
        impl TryFrom<u32> for GgmlType {
            type Error=WeightError;
            fn try_from(id:u32)->Result<Self> {
                match id { $($id=>Ok(Self::$name),)+ _=>Err(invalid(format!("unsupported GGML type {id}"))) }
            }
        }
        impl GgmlType {
            pub fn block_layout(self)->(u64,u64) { match self { $(Self::$name=>($block,$bytes)),+ } }
        }
    }
}
ggml_types! {
    0=>F32(1,4), 1=>F16(1,2), 2=>Q4_0(32,18), 3=>Q4_1(32,20),
    6=>Q5_0(32,22), 7=>Q5_1(32,24), 8=>Q8_0(32,34), 9=>Q8_1(32,36),
    10=>Q2_K(256,84), 11=>Q3_K(256,110), 12=>Q4_K(256,144),
    13=>Q5_K(256,176), 14=>Q6_K(256,210), 15=>Q8_K(256,292),
    16=>IQ2_XXS(256,66),17=>IQ2_XS(256,74),18=>IQ3_XXS(256,98),
    19=>IQ1_S(256,50),20=>IQ4_NL(32,18),21=>IQ3_S(256,110),
    22=>IQ2_S(256,82),23=>IQ4_XS(256,136),
    24=>I8(1,1),25=>I16(1,2),26=>I32(1,4),27=>I64(1,8),28=>F64(1,8),
    29=>IQ1_M(256,56),30=>BF16(1,2),34=>TQ1_0(256,54),35=>TQ2_0(256,66),
    39=>MXFP4(32,17),40=>NVFP4(64,36),
}

impl GgmlType {
    pub fn tensor_bytes(self, shape: &[u64]) -> Result<usize> {
        let (block, bytes) = self.block_layout();
        if !(1..=4).contains(&shape.len()) || shape.contains(&0) || !shape[0].is_multiple_of(block)
        {
            return Err(invalid(format!("invalid {self:?} shape {shape:?}")));
        }
        let blocks = shape[1..]
            .iter()
            .try_fold(shape[0] / block, |n, d| n.checked_mul(*d))
            .ok_or_else(overflow)?;
        usize::try_from(blocks.checked_mul(bytes).ok_or_else(overflow)?).map_err(|_| overflow())
    }
}

/// Array payloads (e.g. vocabulary strings) stay in the first mapping.
#[derive(Debug, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Metadata {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Array {
        element_type: u32,
        count: usize,
        offset: usize,
        bytes: usize,
    },
}
impl Metadata {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(n) => Some(*n),
            Self::Signed(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }
}

impl Checkpoint {
    pub fn metadata_array_bytes(&self, key: &str) -> Option<&[u8]> {
        match self.metadata.get(key)? {
            Metadata::Array { offset, bytes, .. } => {
                Some(&self.shards[0].map[*offset..*offset + *bytes])
            }
            _ => None,
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(overflow)?;
        let bytes = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| invalid("truncated GGUF header"))?;
        self.pos = end;
        Ok(bytes)
    }
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }
    fn string(&mut self) -> Result<&'a str> {
        let len = self.u64()? as usize;
        std::str::from_utf8(self.take(len)?).map_err(|_| invalid("invalid GGUF UTF-8"))
    }
    fn array(&mut self, depth: u32) -> Result<Metadata> {
        if depth > 16 {
            return Err(invalid("excessive GGUF nesting"));
        }
        let element_type = self.u32()?;
        let count = self.u64()? as usize;
        let offset = self.pos;
        match element_type {
            8 => {
                for _ in 0..count {
                    self.string()?;
                }
            }
            9 => {
                for _ in 0..count {
                    self.array(depth + 1)?;
                }
            }
            t => {
                let width = match t {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return Err(invalid("bad array type")),
                };
                let data = self.take(count.checked_mul(width).ok_or_else(overflow)?)?;
                if t == 7 && data.iter().any(|b| *b > 1) {
                    return Err(invalid("bad bool in array"));
                }
            }
        }
        Ok(Metadata::Array {
            element_type,
            count,
            offset,
            bytes: self.pos - offset,
        })
    }
    fn value(&mut self) -> Result<Metadata> {
        use Metadata::*;
        Ok(match self.u32()? {
            0 => Unsigned(u8::from_le_bytes(self.read()?).into()),
            1 => Signed(i8::from_le_bytes(self.read()?).into()),
            2 => Unsigned(u16::from_le_bytes(self.read()?).into()),
            3 => Signed(i16::from_le_bytes(self.read()?).into()),
            4 => Unsigned(self.u32()?.into()),
            5 => Signed(i32::from_le_bytes(self.read()?).into()),
            6 => Float(f32::from_le_bytes(self.read()?).into()),
            7 => Bool(match self.read()? {
                [0] => false,
                [1] => true,
                _ => return Err(invalid("bad bool")),
            }),
            8 => Text(self.string()?.into()),
            9 => self.array(1)?,
            10 => Unsigned(self.u64()?),
            11 => Signed(i64::from_le_bytes(self.read()?)),
            12 => Float(f64::from_le_bytes(self.read()?)),
            t => return Err(invalid(format!("unknown GGUF metadata type {t}"))),
        })
    }
}

pub(super) fn parse(data: &[u8], shard: usize, parts: usize) -> Result<Header> {
    // Bound malformed variable-length fields before scanning or copying them.
    // CT211's largest tokenizer header is under 20 MiB.
    const MAX_HEADER: usize = 256 * 1024 * 1024;
    let mut reader = Reader {
        data: &data[..data.len().min(MAX_HEADER)],
        pos: 0,
    };
    if reader.take(4)? != b"GGUF" || reader.u32()? != 3 {
        return Err(invalid("expected GGUF v3"));
    }
    let tensor_count = reader.u64()?;
    let fields = reader.u64()?;
    let mut metadata = BTreeMap::new();
    for _ in 0..fields {
        let name = reader.string()?;
        if metadata.insert(name.to_owned(), reader.value()?).is_some() {
            return Err(invalid(format!("duplicate key {name}")));
        }
    }
    for (key, expected) in [("split.no", shard), ("split.count", parts)] {
        if let Some(value) = metadata.get(key) {
            if value.as_u64() != Some(expected as u64) {
                return Err(invalid(format!("inconsistent {key}")));
            }
        } else if parts > 1 {
            return Err(invalid(format!("missing {key}")));
        }
    }
    let align = match metadata.get("general.alignment") {
        Some(value) => value.as_u64().ok_or_else(|| invalid("invalid alignment"))? as usize,
        None => 32,
    };
    if !align.is_power_of_two() {
        return Err(invalid("invalid alignment"));
    }
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let rank = reader.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(invalid("invalid GGUF rank"));
        }
        let shape = (0..rank)
            .map(|_| reader.u64())
            .collect::<Result<Vec<_>>>()?;
        let dtype = GgmlType::try_from(reader.u32()?)?;
        let bytes = dtype.tensor_bytes(&shape)?;
        let offset = reader.u64()? as usize;
        if !offset.is_multiple_of(align) {
            return Err(invalid(format!("misaligned tensor {name}")));
        }
        tensors.push((
            name.to_owned(),
            TensorInfo {
                dtype: format!("{dtype:?}"),
                shape,
                shard,
                offset,
                bytes,
            },
        ));
    }
    let data_offset = reader
        .pos
        .checked_next_multiple_of(align)
        .ok_or_else(overflow)?;
    for (_, t) in &mut tensors {
        t.offset = t.offset.checked_add(data_offset).ok_or_else(overflow)?;
    }
    Ok(Header {
        metadata,
        tensors,
        data_offset,
    })
}
