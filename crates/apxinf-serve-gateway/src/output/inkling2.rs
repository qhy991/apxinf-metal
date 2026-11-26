use serde_json::Value;

use super::{find_tool, validate_arguments};

pub(super) enum Header {
    Thinking(usize),
    Text(usize),
    EndSampling(usize),
    EndOfText(usize),
    ToolInvoke { name: String, consumed: usize },
    Incomplete,
    Invalid,
}

const THINKING_TAG: &str = "<|content_thinking|>";
const TEXT_TAG: &str = "<|content_text|>";
const END_SAMPLING_TAG: &str = "<|content_model_end_sampling|>";
const ENDOFTEXT_TAG: &str = "<|endoftext|>";
const TOOL_JSON_TAG: &str = "<|content_invoke_tool_json|>";
pub(super) const END_MESSAGE_TAG: &str = "<|end_message|>";

#[derive(Default)]
pub(super) struct HeaderBoundary;

impl HeaderBoundary {
    pub(super) fn check(&self, pending: &str) -> Header {
        if pending.is_empty() {
            return Header::Incomplete;
        }
        if pending.starts_with(THINKING_TAG) {
            return Header::Thinking(THINKING_TAG.len());
        }
        if pending.starts_with(TEXT_TAG) {
            return Header::Text(TEXT_TAG.len());
        }
        if pending.starts_with(END_SAMPLING_TAG) {
            return Header::EndSampling(END_SAMPLING_TAG.len());
        }
        if pending.starts_with(ENDOFTEXT_TAG) {
            return Header::EndOfText(ENDOFTEXT_TAG.len());
        }
        if [THINKING_TAG, TEXT_TAG, END_SAMPLING_TAG, ENDOFTEXT_TAG]
            .iter()
            .any(|tag| tag.starts_with(pending))
        {
            return Header::Incomplete;
        }
        if let Some(pos) = pending.find(TOOL_JSON_TAG) {
            let name = pending[..pos].trim();
            if name.is_empty() || !valid_name(name) {
                return Header::Invalid;
            }
            return Header::ToolInvoke {
                name: name.to_owned(),
                consumed: pos + TOOL_JSON_TAG.len(),
            };
        }
        // If pending starts with a valid tool name (or prefix of TOOL_JSON_TAG), keep waiting.
        if let Some(lt) = pending.find('<') {
            let name = pending[..lt].trim();
            let suffix = &pending[lt..];
            if !name.is_empty() && valid_name(name) && TOOL_JSON_TAG.starts_with(suffix) {
                return Header::Incomplete;
            }
            return Header::Invalid;
        }
        if pending.len() > 256 || !pending.chars().all(name_character) {
            return Header::Invalid;
        }
        Header::Incomplete
    }
}

#[derive(Default)]
pub(super) struct ToolJsonBoundary {
    pub(super) expected_name: String,
    scanned: usize,
    in_string: bool,
    escaped: bool,
}

impl ToolJsonBoundary {
    pub(super) fn new(expected_name: String) -> Self {
        Self {
            expected_name,
            scanned: 0,
            in_string: false,
            escaped: false,
        }
    }

    pub(super) fn find_end(&mut self, pending: &str) -> Option<usize> {
        while self.scanned < pending.len() {
            let remaining = &pending[self.scanned..];
            let character = remaining.chars().next().unwrap();
            if !self.in_string && character == '<' {
                if remaining.starts_with(END_MESSAGE_TAG) {
                    return Some(self.scanned);
                }
                if END_MESSAGE_TAG.starts_with(remaining) {
                    return None;
                }
            }
            if self.escaped {
                self.escaped = false;
            } else if self.in_string && character == '\\' {
                self.escaped = true;
            } else if character == '"' {
                self.in_string = !self.in_string;
            }
            self.scanned += character.len_utf8();
        }
        None
    }
}

pub(super) fn parse_tool(
    expected_name: &str,
    body: &str,
    tools: &[Value],
) -> Result<(String, Value), String> {
    let body = body.trim();
    let value = crate::contracts::parse_document(body.as_bytes())
        .map_err(|_| "The model emitted invalid Inkling2 tool JSON.")?;
    let object = value
        .as_object()
        .ok_or("The Inkling2 tool call must be a JSON object.")?;
    if object.keys().any(|k| k != "name" && k != "args") {
        return Err("The Inkling2 tool call contains an unknown field.".into());
    }
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .ok_or("The Inkling2 tool call has no name.")?
        .to_owned();
    if !expected_name.is_empty() && name != expected_name {
        return Err("The Inkling2 tool call header name does not match its JSON name.".into());
    }
    let input = object
        .get("args")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    let schema = find_tool(tools, &name)?;
    if !input.is_object() {
        return Err("Tool arguments must be an object.".into());
    }
    validate_arguments(&input, &schema["parameters"])?;
    Ok((name, input))
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(name_character)
}

fn name_character(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::{anthropic_blocks, OutputParser, OutputProfile, Part};

    fn tools() -> Vec<serde_json::Value> {
        vec![
            json!({
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "required": ["filePath"],
                        "additionalProperties": false,
                        "properties": {
                            "filePath": {"type": "string"},
                            "limit": {"type": "integer"}
                        }
                    }
                }
            }),
            json!({
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "required": ["filePath", "content"],
                        "additionalProperties": false,
                        "properties": {
                            "filePath": {"type": "string"},
                            "content": {"type": "string"}
                        }
                    }
                }
            }),
        ]
    }

    #[test]
    fn streams_thinking_text_and_tool_call_across_char_boundaries() {
        let output = concat!(
            "<|message_model|><|content_thinking|>Let me check the file.<|end_message|>",
            "<|message_model|><|content_text|>Reading now.<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"filePath\":\"src/main.rs\",\"limit\":50}}<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        let mut parser = OutputParser::with_profile(tools(), OutputProfile::Inkling2);
        let mut parts = Vec::new();
        for ch in output.chars() {
            parts.extend(parser.push(&ch.to_string(), false).unwrap());
        }
        parts.extend(parser.push("", true).unwrap());
        assert_eq!(parser.tool_count, 1);
        let blocks = anthropic_blocks(&parts);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], json!({"type": "text", "text": "Reading now."}));
        assert_eq!(blocks[1]["type"], "tool_use");
        assert_eq!(blocks[1]["name"], "read");
        assert_eq!(
            blocks[1]["input"],
            json!({"filePath": "src/main.rs", "limit": 50})
        );
    }

    #[test]
    fn preserves_end_message_literal_inside_json_string() {
        let output = concat!(
            "<|message_model|>write<|content_invoke_tool_json|>",
            "{\"name\":\"write\",\"args\":{\"filePath\":\"note.txt\",\"content\":\"keep <|end_message|> literal\"}}",
            "<|end_message|><|content_model_end_sampling|>"
        );
        let mut parser = OutputParser::with_profile(tools(), OutputProfile::Inkling2);
        let parts = parser.push(output, true).unwrap();
        assert_eq!(
            parts,
            vec![Part::Tool {
                id: match &parts[0] {
                    Part::Tool { id, .. } => id.clone(),
                    _ => unreachable!(),
                },
                name: "write".into(),
                input: json!({"filePath": "note.txt", "content": "keep <|end_message|> literal"}),
            }]
        );
    }

    #[test]
    fn rejects_mismatched_tool_name_or_incomplete_block() {
        let mut parser = OutputParser::with_profile(tools(), OutputProfile::Inkling2);
        assert!(parser
            .push(
                "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{}}<|end_message|>",
                true
            )
            .is_err());

        let mut parser = OutputParser::with_profile(tools(), OutputProfile::Inkling2);
        assert!(parser
            .push("<|message_model|><|content_thinking|>unclosed", true)
            .is_err());
    }
}
