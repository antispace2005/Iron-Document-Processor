//! Deterministic paragraph and Markdown repairs without changing OCR words.
use crate::document_regions::Route;
const CODE_FENCE: &str = "\u{60}\u{60}\u{60}";

pub fn body_label(label: &str) -> bool {
    matches!(label, "text" | "content" | "abstract" | "reference_content")
}
pub fn starts_option(text: &str) -> bool {
    let text = text.trim_start();
    if option_marker(text).is_some() {
        return true;
    }
    let n = text
        .chars()
        .take(5)
        .take_while(char::is_ascii_digit)
        .count();
    (n > 0
        && text
            .as_bytes()
            .get(n)
            .is_some_and(|&c| matches!(c, b'.' | b')' | b':')))
        || text.starts_with("- ")
        || text.starts_with("* ")
        || text.starts_with("• ")
        || text.starts_with("# ")
        || text.starts_with("> ")
}
fn option_marker(text: &str) -> Option<(u8, usize)> {
    let b = text.as_bytes();
    if b.len() >= 4
        && b[0] == b'('
        && b[1].is_ascii_alphabetic()
        && b[2] == b')'
        && b[3].is_ascii_whitespace()
    {
        return Some((b[1].to_ascii_lowercase(), 3));
    }
    if b.len() >= 3
        && b[0].is_ascii_alphabetic()
        && matches!(b[1], b')' | b'.')
        && b[2].is_ascii_whitespace()
    {
        return Some((b[0].to_ascii_lowercase(), 2));
    }
    None
}
pub fn can_join(a: &str, b: &str) -> bool {
    let a = a.trim();
    let b = b.trim();
    if a.is_empty()
        || b.is_empty()
        || starts_option(b)
        || a.contains(CODE_FENCE)
        || b.contains(CODE_FENCE)
        || a.starts_with('>')
        || b.starts_with('>')
        || a.ends_with(':')
        || a.ends_with('：')
        || b.to_ascii_lowercase().starts_with("question ")
    {
        return false;
    }
    if a.ends_with(['.', '?', '!', '。', '！', '？', '؟', ';', '；']) {
        return false;
    }
    if a.split_whitespace().count() < 3 {
        return false;
    }
    let first = b.chars().next().unwrap();
    first.is_lowercase()
        || ",;，；)]）".contains(first)
        || (a.ends_with('-') && first.is_alphabetic() && !first.is_uppercase())
}
pub fn join(a: &str, b: &str) -> String {
    let a = a.trim_end();
    let b = b.trim_start();
    if let Some(prev) = a.strip_suffix('-') {
        if prev.chars().last().is_some_and(char::is_alphabetic)
            && b.chars().next().is_some_and(char::is_lowercase)
        {
            return format!("{prev}{b}");
        }
    }
    let cjk = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
    let no_space = a.chars().last().is_some_and(cjk)
        || b.chars()
            .next()
            .is_some_and(|c| cjk(c) || "。；，！？：".contains(c));
    format!("{a}{}{b}", if no_space { "" } else { " " })
}

fn replace_pairs(
    text: &str,
    open: &str,
    close: &str,
    render_open: &str,
    render_close: &str,
) -> String {
    let mut rest = text;
    let mut out = String::new();
    while let Some(i) = rest.find(open) {
        out.push_str(&rest[..i]);
        let content = &rest[i + open.len()..];
        if let Some(j) = content.find(close) {
            out.push_str(render_open);
            out.push_str(&content[..j]);
            out.push_str(render_close);
            rest = &content[j + close.len()..];
        } else {
            out.push_str(&rest[i..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}
fn escaped(s: &str, i: usize) -> bool {
    s.as_bytes()[..i]
        .iter()
        .rev()
        .take_while(|&&c| c == b'\\')
        .count()
        % 2
        == 1
}

/// Escape ordinary monetary amounts while preserving balanced formulas.
fn protect_currency(text: &str) -> String {
    let mut out = String::new();
    let bytes = text.as_bytes();
    let mut cursor = 0;
    for (i, ch) in text.char_indices() {
        if ch != '$' || escaped(text, i) || i < cursor {
            continue;
        }
        if bytes.get(i + 1) == Some(&b'$') {
            if let Some(end) = text[i + 2..].find("$$") {
                out.push_str(&text[cursor..i + 2 + end + 2]);
                cursor = i + 2 + end + 2;
            }
            continue;
        }
        if !bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
            if let Some(end) = text[i + 1..].find('$') {
                let end = i + 1 + end;
                if !text[i + 1..end].contains('\n') {
                    out.push_str(&text[cursor..=end]);
                    cursor = end + 1;
                    continue;
                }
            }
            continue;
        }
        let mut end = i + 1;
        while bytes
            .get(end)
            .is_some_and(|b| b.is_ascii_digit() || matches!(*b, b'.' | b','))
        {
            end += 1;
        }
        if bytes.get(end) == Some(&b'$') {
            out.push_str(&text[cursor..=end]);
            cursor = end + 1;
            continue;
        }
        if let Some(j) = text[end..].find('$') {
            let close = end + j;
            if !text[i..close].contains('\n')
                && !bytes
                    .get(close + 1)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'\\')
            {
                out.push_str(&text[cursor..=close]);
                cursor = close + 1;
                continue;
            }
        }
        out.push_str(&text[cursor..i]);
        out.push('\\');
        out.push('$');
        cursor = i + 1;
    }
    out.push_str(&text[cursor..]);
    out
}
fn split_options(text: &str) -> (String, usize) {
    let mut count = 0;
    let mut out = Vec::new();
    for line in text.split('\n') {
        let mut markers = Vec::new();
        let mut math = false;
        let mut prev = None;
        for (i, ch) in line.char_indices() {
            if ch == '$' && !escaped(line, i) {
                math = !math
            }
            if !math && prev.is_none_or(char::is_whitespace) {
                if let Some((letter, _)) = option_marker(&line[i..]) {
                    if (b'a'..=b'h').contains(&letter) {
                        markers.push((i, letter));
                    }
                }
            }
            prev = Some(ch);
        }
        let valid = markers.len() >= 2 && markers.windows(2).all(|w| w[1].1 == w[0].1 + 1);
        if valid {
            let mut start = 0;
            for (i, _) in markers {
                if i > 0 && !line[start..i].trim().is_empty() {
                    out.push(line[start..i].trim_end().to_owned());
                    count += 1;
                    start = i;
                }
            }
            out.push(line[start..].to_owned());
        } else {
            out.push(line.to_owned());
        }
    }
    (out.join("\n"), count)
}

fn unwrap_formula(mut t: &str) -> &str {
    t = t.trim();
    for (open, close) in [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")] {
        if let Some(inner) = t.strip_prefix(open).and_then(|t| t.strip_suffix(close)) {
            return inner.trim();
        }
    }
    // A formula-classified region can have a missing opening or closing
    // wrapper; restore the wrapper during rendering rather than nesting it.
    for open in ["$$", "\\[", "\\(", "$"] {
        if let Some(inner) = t.strip_prefix(open) {
            t = inner.trim();
            break;
        }
    }
    for close in ["$$", "\\]", "\\)", "$"] {
        if let Some(inner) = t.strip_suffix(close) {
            t = inner.trim();
            break;
        }
    }
    t
}
pub fn format_text(text: &str, route: Route, label: &str) -> (String, usize) {
    if route == Route::Formula {
        let t = unwrap_formula(text);
        if t.is_empty() {
            return (String::new(), 0);
        }
        let formatted = if label == "inline_formula" {
            format!("{}{}{}", '$', t, '$')
        } else {
            format!("$$\n{t}\n$$")
        };
        let count = usize::from(formatted != text.trim());
        return (formatted, count);
    }
    if !matches!(route, Route::Ocr) {
        return (text.to_owned(), 0);
    }
    if label == "algorithm" || text.contains(CODE_FENCE) {
        return (text.to_owned(), 0);
    }
    let a = replace_pairs(text, "\\(", "\\)", "$", "$");
    let b = replace_pairs(&a, "\\[", "\\]", "$$\n", "\n$$");
    let c = protect_currency(&b);
    let (d, n) = split_options(&c);
    (d, n + usize::from(c != text))
}
fn math_key(text: &str) -> String {
    let mut s = text.to_owned();
    for command in [
        "\\mathrm",
        "\\mathbf",
        "\\mathit",
        "\\text",
        "\\left",
        "\\right",
        "\\displaystyle",
    ] {
        s = s.replace(command, "");
    }
    s.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '{' | '}' | '$'))
        .collect()
}
pub fn contains_recognized_formula(body: &str, formula: &str) -> bool {
    let normalized = replace_pairs(
        &replace_pairs(body, "\\(", "\\)", "$", "$"),
        "\\[",
        "\\]",
        "$",
        "$",
    );
    let target = math_key(unwrap_formula(formula));
    if target.is_empty() {
        return false;
    }
    let parts: Vec<_> = normalized.split('$').collect();
    parts.iter().enumerate().any(|(i, p)| {
        i % 2 == 1 && i + 1 < parts.len() && {
            let k = math_key(p);
            k == target || target.chars().count() >= 3 && k.contains(&target)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paragraph_and_enumeration() {
        assert!(can_join("This process continues onto the", "next page"));
        assert!(!can_join(
            "Consider the following options",
            "(b) Choose one"
        ));
        assert_eq!(join("inter-", "rupted words"), "interrupted words");
    }
    #[test]
    fn formulas_currency_and_options() {
        let (s, _) = format_text(
            r"Cost $10 and $20. Let \(x=1\). (a) red (b) blue",
            Route::Ocr,
            "text",
        );
        assert!(s.contains(r"\$10 and \$20"), "{s}");
        assert!(s.contains("$x=1$"));
        assert!(s.contains("\n(a) red\n(b) blue"));
        assert!(contains_recognized_formula(
            r"find \(D_4(p,q)\)",
            r"\[\mathrm{D}_{4}(\mathrm{p},\mathrm{q})\]"
        ));
    }
}
