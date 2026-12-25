use std::fs;
use std::path::{Path, PathBuf};

use crate::Result;

/// Standalone spoken filler words removed when `--clean` is enabled.
const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "er", "erm", "hmm", "ah"];

/// A custom spoken-phrase -> replacement rule loaded from a vocab file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabRule {
    pub from: String,
    pub to: String,
}

/// Optional glossary of developer terms / replacements (`spoken => replacement`).
#[derive(Debug, Clone, Default)]
pub struct Vocab {
    rules: Vec<VocabRule>,
}

impl Vocab {
    /// Parse rules from text lines of the form `spoken => replacement`.
    /// Blank lines and lines starting with `#` are ignored.
    pub fn parse(content: &str) -> Self {
        let mut rules = Vec::new();
        for raw in content.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((lhs, rhs)) = line.split_once("=>") {
                let from = lhs.trim();
                let to = rhs.trim();
                if !from.is_empty() {
                    rules.push(VocabRule {
                        from: from.to_string(),
                        to: to.to_string(),
                    });
                }
            }
        }
        // Longest phrases first so multi-word rules win over shorter sub-phrases.
        rules.sort_by_key(|a| std::cmp::Reverse(a.from.chars().count()));
        Self { rules }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        Ok(Self::parse(&content))
    }

    /// Return the default user vocab path (`dirs::config_dir()/yappy/vocab.txt`:
    /// `~/Library/Application Support/yappy/vocab.txt` on macOS,
    /// `~/.config/yappy/vocab.txt` on Linux, `%APPDATA%\yappy\vocab.txt` on Windows).
    pub fn default_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("yappy").join("vocab.txt"))
    }

    /// Load the default vocab file if it exists, logging a warning on read errors.
    pub fn load_default_if_present() -> Self {
        let Some(path) = Self::default_path() else {
            return Self::default();
        };
        if !path.is_file() {
            return Self::default();
        }
        match Self::from_file(&path) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("yappy: warning: failed reading '{}': {err}", path.display());
                Self::default()
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Single-pass, longest-match-first, case-insensitive whole-word/phrase replacement.
    /// Replaced spans are never re-scanned by subsequent rules (preventing cascading rewrites).
    pub fn apply(&self, input: &str) -> String {
        if self.rules.is_empty() || input.is_empty() {
            return input.to_string();
        }
        let spans = self.split_spans(input);
        let mut out = String::with_capacity(input.len());
        for span in spans {
            match span {
                Span::Raw(s) => out.push_str(s),
                Span::Replaced(s) => out.push_str(s),
            }
        }
        tidy_spacing_and_punctuation(&out)
    }

    fn split_spans<'a>(&'a self, input: &'a str) -> Vec<Span<'a>> {
        let mut spans = Vec::new();
        let mut cursor = 0usize;
        let mut raw_start = 0usize;

        while cursor < input.len() {
            let mut matched: Option<(usize, &'a str)> = None;

            if is_left_boundary(input, cursor) {
                for rule in &self.rules {
                    if let Some(end) = match_phrase_ci_at(input, cursor, &rule.from) {
                        if is_right_boundary(input, end) {
                            matched = Some((end, rule.to.as_str()));
                            break;
                        }
                    }
                }
            }

            if let Some((end, replacement)) = matched {
                if cursor > raw_start {
                    spans.push(Span::Raw(&input[raw_start..cursor]));
                }
                spans.push(Span::Replaced(replacement));
                cursor = end;
                raw_start = end;
            } else {
                let step = input[cursor..].chars().next().map_or(1, char::len_utf8);
                cursor += step;
            }
        }

        if raw_start < input.len() {
            spans.push(Span::Raw(&input[raw_start..]));
        }
        spans
    }
}

enum Span<'a> {
    Raw(&'a str),
    Replaced(&'a str),
}

/// Remove standalone speech fillers ("um", "uh", "erm", etc.) and tidy whitespace/punctuation.
pub fn strip_fillers(input: &str) -> String {
    strip_fillers_inner(input, true)
}

fn strip_fillers_inner(input: &str, at_start_of_utterance: bool) -> String {
    let mut kept: Vec<String> = Vec::new();
    let mut capitalize_next = false;
    let mut pending_lead = String::new();

    for raw_token in input.split_whitespace() {
        let (lead, core, trail) = split_punctuation(raw_token);
        let lower = core.to_ascii_lowercase();

        // Do not strip code-wrapped or flag-like tokens (`er`, 'um', --er).
        let is_code_like = lead.contains(['`', '\'', '-']) || trail.contains(['`', '\'']);

        if !core.is_empty() && !is_code_like && FILLERS.contains(&lower.as_str()) {
            let at_sentence_start = (kept.is_empty() && at_start_of_utterance)
                || kept.last().is_some_and(|prev| ends_sentence(prev));
            if at_sentence_start && core.chars().next().is_some_and(|c| c.is_uppercase()) {
                capitalize_next = true;
            }

            // Preserve opening delimiters (e.g. `"(um hello)"` -> `"(hello)"`),
            // skipping balanced same-token delimiters like `"(um)"`.
            for ch in lead.chars() {
                let matching_closer = match ch {
                    '(' => Some(')'),
                    '[' => Some(']'),
                    '{' => Some('}'),
                    '"' => Some('"'),
                    '\u{201c}' => Some('\u{201d}'),
                    _ => None,
                };
                if let Some(closer) = matching_closer {
                    if !trail.contains(closer) {
                        pending_lead.push(ch);
                    }
                }
            }

            // Preserve sentence-ending punctuation (`.`, `?`, `!`) and closing delimiters
            // cleanly onto the previous kept token.
            let terminal: String = trail
                .chars()
                .filter(|c| matches!(c, '.' | '?' | '!'))
                .collect();
            let closers: String = trail
                .chars()
                .filter(|c| matches!(c, ')' | ']' | '}' | '"' | '\u{201d}'))
                .collect();

            if !kept.is_empty() && (!terminal.is_empty() || !closers.is_empty()) {
                if let Some(prev) = kept.last_mut() {
                    if !terminal.is_empty() {
                        // Replace weak trailing comma/semicolon/colon before attaching `.`/`?`/`!`.
                        while prev.ends_with([',', ';', ':']) {
                            prev.pop();
                        }
                        if !prev.ends_with(['.', '?', '!']) {
                            prev.push_str(&terminal);
                        }
                    }
                    if !closers.is_empty() {
                        // Only attach a closer if `prev` (or earlier kept tokens) has a matching opener.
                        for c in closers.chars() {
                            if has_unmatched_opener(&kept, c) {
                                if let Some(last) = kept.last_mut() {
                                    while last.ends_with([',', ';', ':']) {
                                        last.pop();
                                    }
                                    last.push(c);
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        let mut token = format!("{pending_lead}{lead}{core}{trail}");
        pending_lead.clear();
        if capitalize_next {
            token = capitalize_first_token_char(&token);
            capitalize_next = false;
        }
        kept.push(token);
    }

    let joined = kept.join(" ");
    tidy_spacing_and_punctuation(&joined)
}

/// Post-process a transcript: match custom vocab phrases in a single pass first
/// (so multi-word vocab rules like `er diagram => ER diagram` are protected),
/// then strip fillers only from non-vocab spans when `clean` is true.
pub fn post_process(input: &str, clean: bool, vocab: &Vocab) -> String {
    if input.trim().is_empty() {
        return String::new();
    }
    if vocab.is_empty() {
        return if clean {
            strip_fillers(input)
        } else {
            input.trim().to_string()
        };
    }

    let spans = vocab.split_spans(input);
    let mut out = String::with_capacity(input.len());
    for (idx, span) in spans.into_iter().enumerate() {
        let piece = match span {
            Span::Raw(s) if clean => {
                let lead_ws = s.starts_with(char::is_whitespace);
                let trail_ws = s.ends_with(char::is_whitespace);
                let cleaned = strip_fillers_inner(s, idx == 0);
                let mut rebuilt = String::new();
                if lead_ws && !out.is_empty() && !out.ends_with(char::is_whitespace) {
                    rebuilt.push(' ');
                }
                rebuilt.push_str(&cleaned);
                if trail_ws && !cleaned.is_empty() {
                    rebuilt.push(' ');
                }
                rebuilt
            }
            Span::Raw(s) => s.to_string(),
            Span::Replaced(s) => s.to_string(),
        };
        out.push_str(&piece);
    }

    tidy_spacing_and_punctuation(&out)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_left_boundary(text: &str, byte_idx: usize) -> bool {
    byte_idx == 0 || !text[..byte_idx].chars().next_back().is_some_and(is_word_char)
}

fn is_right_boundary(text: &str, byte_idx: usize) -> bool {
    byte_idx == text.len() || !text[byte_idx..].chars().next().is_some_and(is_word_char)
}

/// Match `phrase` at `text[start..]` case-insensitively (Unicode-safe, normalizing
/// runs of whitespace between words in multi-word phrases). Returns the end byte index.
fn match_phrase_ci_at(text: &str, start: usize, phrase: &str) -> Option<usize> {
    let mut t_iter = text[start..].char_indices().peekable();
    let mut p_chars = phrase.chars().peekable();
    let mut end_rel = 0usize;

    while let Some(pc) = p_chars.next() {
        if pc.is_whitespace() {
            // Skip any extra spaces in phrase.
            while p_chars.peek().is_some_and(|c| c.is_whitespace()) {
                p_chars.next();
            }
            // Require at least one whitespace character in text.
            let mut saw_ws = false;
            while let Some(&(idx, tc)) = t_iter.peek() {
                if tc.is_whitespace() {
                    saw_ws = true;
                    end_rel = idx + tc.len_utf8();
                    t_iter.next();
                } else {
                    break;
                }
            }
            if !saw_ws {
                return None;
            }
            continue;
        }

        let (idx, tc) = t_iter.next()?;
        if !tc.to_lowercase().eq(pc.to_lowercase()) {
            return None;
        }
        end_rel = idx + tc.len_utf8();
    }

    Some(start + end_rel)
}

fn ends_sentence(token: &str) -> bool {
    let trimmed = token.trim_end_matches(['"', '\'', ')', ']', '}', '\u{201d}']);
    trimmed.ends_with(['.', '?', '!'])
}

fn has_unmatched_opener(tokens: &[String], closer: char) -> bool {
    let opener = match closer {
        ')' => '(',
        ']' => '[',
        '}' => '{',
        '\u{201d}' => '\u{201c}',
        '"' => '"',
        _ => return false,
    };
    let mut open_count = 0usize;
    let mut close_count = 0usize;
    for t in tokens {
        for ch in t.chars() {
            if ch == opener {
                open_count += 1;
            } else if ch == closer {
                close_count += 1;
            }
        }
    }
    if opener == closer {
        open_count % 2 == 1
    } else {
        open_count > close_count
    }
}

fn split_punctuation(token: &str) -> (&str, &str, &str) {
    let start = token
        .char_indices()
        .find(|(_, c)| c.is_alphanumeric())
        .map_or(token.len(), |(i, _)| i);
    let end = token
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_alphanumeric())
        .map_or(start, |(i, c)| i + c.len_utf8());
    (&token[..start], &token[start..end], &token[end..])
}

/// Capitalize the first alphanumeric character of `s` only if it is alphabetic
/// (leaves `"2nd"` and `"10ms"` untouched).
fn capitalize_first_token_char(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut done = false;
    for ch in s.chars() {
        if !done && ch.is_alphanumeric() {
            done = true;
            if ch.is_alphabetic() {
                for up in ch.to_uppercase() {
                    out.push(up);
                }
            } else {
                out.push(ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn tidy_spacing_and_punctuation(s: &str) -> String {
    // Collapse consecutive spaces without destroying explicit newlines.
    let mut collapsed = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch == ' ' {
            if !prev_space {
                collapsed.push(' ');
            }
            prev_space = true;
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }

    let mut out = collapsed;
    for (pat, rep) in [
        (" ,", ","),
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ;", ";"),
        (",,", ","),
        (",.", "."),
        (",?", "?"),
        (",!", "!"),
        (";.", "."),
        (";?", "?"),
        (";!", "!"),
        (", .", "."),
    ] {
        while out.contains(pat) {
            out = out.replace(pat, rep);
        }
    }
    out.trim().trim_start_matches([',', ';']).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_fillers_removes_standalone_fillers_and_preserves_real_words() {
        assert_eq!(
            strip_fillers("Um, fix the uh error in umbrella.rs, hmm."),
            "Fix the error in umbrella.rs."
        );
        assert_eq!(
            strip_fillers("uhh create a new branch"),
            "create a new branch"
        );
    }

    #[test]
    fn strip_fillers_handles_mid_sentence_caps_parens_digits_and_punctuation() {
        assert_eq!(strip_fillers("Hello. Um, world."), "Hello. World.");
        assert_eq!(strip_fillers("Wait! Uh, stop."), "Wait! Stop.");
        assert_eq!(strip_fillers("Hello, um?"), "Hello?");
        assert_eq!(strip_fillers("(um hello)"), "(hello)");
        assert_eq!(strip_fillers("(yes, um)"), "(yes)");
        assert_eq!(strip_fillers("Um, 2nd floor"), "2nd floor");
        assert_eq!(strip_fillers("pass --er flag"), "pass --er flag");
    }

    #[test]
    fn vocab_is_single_pass_respects_underscores_and_protects_from_clean() {
        let vocab = Vocab::parse(
            r#"
            # Developer glossary
            fmpeg => FFmpeg
            auth dot rs => auth.rs
            rs => Rust
            id => ID
            er diagram => ER diagram
            cube control => kubectl
            "#,
        );

        // Single-pass: `auth dot rs` -> `auth.rs` is NOT rewritten to `auth.Rust`.
        assert_eq!(
            post_process("Um, fix auth dot rs and user_id without Fmpeg.", true, &vocab),
            "Fix auth.rs and user_id without FFmpeg."
        );

        // Multi-word vocab containing filler `er` is protected from `--clean`.
        assert_eq!(
            post_process("Draw an er diagram using cube  control.", true, &vocab),
            "Draw an ER diagram using kubectl."
        );
    }

    #[test]
    fn vocab_handles_unicode_case_folding_and_empty_replacements() {
        let vocab = Vocab::parse("café => Café\nplease => \n");
        assert_eq!(post_process("please open CAFÉ now", false, &vocab), "open Café now");
    }
}
