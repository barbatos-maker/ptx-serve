//! Framing IDs are inserted explicitly. None participates in text BPE.
pub const TEXT_VOCAB_SIZE: u32 = 199998;
pub const VOCAB_SIZE: u32 = 200058;

macro_rules! special_tokens {
    ($($name:ident = $id:literal => $spelling:literal,)+) => {
        $(pub const $name: u32 = $id;)+

        pub const SPECIAL_TOKENS: [(u32, &str); (VOCAB_SIZE - TEXT_VOCAB_SIZE) as usize] = [
            $(($id, $spelling),)+
        ];

        pub const fn spelling(id: u32) -> Option<&'static str> {
            match id {
                $($id => Some($spelling),)+
                _ => None,
            }
        }
    };
}

special_tokens! {
    UNUSED = 199998 => "<|unused|>",
    PAD = 199999 => "<|endoftext|>",
    MSG_USER = 200000 => "<|message_user|>",
    MSG_MODEL = 200001 => "<|message_model|>",
    MSG_SYSTEM = 200002 => "<|message_system|>",
    MSG_TOOL = 200003 => "<|message_tool|>",
    TEXT_START = 200004 => "<|content_text|>",
    IMAGE = 200005 => "<|content_image|>",
    EOS = 200006 => "<|content_model_end_sampling|>",
    UNUSED_200007 = 200007 => "<|unused_200007|>",
    THINK_START = 200008 => "<|content_thinking|>",
    UNUSED_200009 = 200009 => "<|unused_200009|>",
    END_MESSAGE = 200010 => "<|end_message|>",
    UNUSED_200011 = 200011 => "<|unused_200011|>",
    UNUSED_200012 = 200012 => "<|unused_200012|>",
    UNUSED_200013 = 200013 => "<|unused_200013|>",
    UNUSED_200014 = 200014 => "<|unused_200014|>",
    UNUSED_200015 = 200015 => "<|unused_200015|>",
    UNUSED_200016 = 200016 => "<|unused_200016|>",
    UNUSED_200017 = 200017 => "<|unused_200017|>",
    UNUSED_200018 = 200018 => "<|unused_200018|>",
    UNUSED_200019 = 200019 => "<|unused_200019|>",
    UNUSED_200020 = 200020 => "<|unused_200020|>",
    UNUSED_200021 = 200021 => "<|unused_200021|>",
    TOOL_ERROR = 200022 => "<|content_tool_error|>",
    UNUSED_200023 = 200023 => "<|unused_200023|>",
    XML = 200024 => "<|content_xml|>",
    UNUSED_200025 = 200025 => "<|unused_200025|>",
    UNUSED_200026 = 200026 => "<|unused_200026|>",
    UNUSED_200027 = 200027 => "<|unused_200027|>",
    BOS = 200028 => "<|begin_of_text|>",
    UNUSED_200029 = 200029 => "<|unused_200029|>",
    UNUSED_200030 = 200030 => "<|unused_200030|>",
    UNUSED_200031 = 200031 => "<|unused_200031|>",
    UNUSED_200032 = 200032 => "<|unused_200032|>",
    UNUSED_200033 = 200033 => "<|unused_200033|>",
    UNUSED_200034 = 200034 => "<|unused_200034|>",
    UNUSED_200035 = 200035 => "<|unused_200035|>",
    UNUSED_200036 = 200036 => "<|unused_200036|>",
    UNUSED_200037 = 200037 => "<|unused_200037|>",
    UNUSED_200038 = 200038 => "<|unused_200038|>",
    UNUSED_200039 = 200039 => "<|unused_200039|>",
    UNUSED_200040 = 200040 => "<|unused_200040|>",
    UNUSED_200041 = 200041 => "<|unused_200041|>",
    UNUSED_200042 = 200042 => "<|unused_200042|>",
    UNUSED_200043 = 200043 => "<|unused_200043|>",
    UNUSED_200044 = 200044 => "<|unused_200044|>",
    UNUSED_200045 = 200045 => "<|unused_200045|>",
    UNUSED_200046 = 200046 => "<|unused_200046|>",
    UNUSED_200047 = 200047 => "<|unused_200047|>",
    UNUSED_200048 = 200048 => "<|unused_200048|>",
    TOOL_START = 200049 => "<|content_invoke_tool_json|>",
    UNUSED_200050 = 200050 => "<|unused_200050|>",
    UNUSED_200051 = 200051 => "<|unused_200051|>",
    UNUSED_200052 = 200052 => "<|unused_200052|>",
    UNUSED_200053 = 200053 => "<|unused_200053|>",
    VISION_PAD = 200054 => "<|unused_200054|>",
    UNUSED_200055 = 200055 => "<|unused_200055|>",
    DFLASH2_MASK = 200056 => "<|unused_200056|>",
    TOOL_TEXT = 200057 => "<|content_invoke_tool_text|>",
}

pub const END_SAMPLING: u32 = EOS;
pub const THINK_END: u32 = END_MESSAGE;
