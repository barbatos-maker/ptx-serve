use crate::{Delta, FunctionDelta, ToolCallDelta};
use uuid::Uuid;

/// Coalesce fragments within one push. A call receives its ID and name
/// exactly once. All subsequent fragments address it by the same index.
pub(crate) fn call_delta<'a>(d: &'a mut Delta, index: usize, name: Option<&str>) -> &'a mut String {
    if d.tool_calls.last().is_none_or(|c| c.index != index) {
        d.tool_calls.push(ToolCallDelta {
            index,
            id: name.map(|_| format!("chatcmpl-tool-{:016x}", Uuid::new_v4().as_u64_pair().1)),
            kind: name.map(|_| "function"),
            function: FunctionDelta {
                name: name.map(str::to_owned),
                arguments: String::new(),
            },
        });
    }
    &mut d.tool_calls.last_mut().unwrap().function.arguments
}
