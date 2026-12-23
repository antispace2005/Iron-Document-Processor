//! Loss-preserving table normalization and continuation.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Cell {
    pub row: usize,
    pub column: usize,
    pub rowspan: usize,
    pub colspan: usize,
    pub text: String,
    pub header: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Table {
    pub rows: usize,
    pub columns: usize,
    pub cells: Vec<Cell>,
    pub padded_cells: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct MergeEvidence {
    pub repeated_headers: usize,
    pub reason: &'static str,
}

impl Table {
    pub fn parse(text: &str) -> Option<Self> {
        let mut table = if text.contains("<fcel>") || text.contains("<ecel>") {
            parse_otsl(text)?
        } else if text.to_ascii_lowercase().contains("<table") {
            parse_html(text)?
        } else {
            parse_delimited(text)?
        };
        if table.rows == 0 || table.columns == 0 || table.rows > 10_000 || table.columns > 250 {
            return None;
        }
        table.pad();
        Some(table)
    }

    fn pad(&mut self) {
        let mut covered = vec![false; self.rows * self.columns];
        for cell in &self.cells {
            for y in cell.row..(cell.row + cell.rowspan).min(self.rows) {
                for x in cell.column..(cell.column + cell.colspan).min(self.columns) {
                    covered[y * self.columns + x] = true;
                }
            }
        }
        for (i, used) in covered.into_iter().enumerate() {
            if !used {
                self.cells.push(Cell {
                    row: i / self.columns,
                    column: i % self.columns,
                    rowspan: 1,
                    colspan: 1,
                    text: String::new(),
                    header: false,
                });
                self.padded_cells += 1;
            }
        }
        self.cells.sort_by_key(|c| (c.row, c.column));
    }

    pub fn text(&self) -> String {
        self.cells
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn row_values(&self, row: usize) -> Vec<String> {
        (0..self.columns)
            .map(|x| {
                self.cells
                    .iter()
                    .find(|c| c.row == row && c.column == x)
                    .map(|c| canonical(&c.text))
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Only remove rows that match and whose rowspans do not cross the cut.
    pub fn repeated_headers(&self, next: &Self) -> usize {
        if self.columns != next.columns {
            return 0;
        }
        let mut count = 0;
        let mut alphabetic = false;
        let max = self.rows.min(next.rows.saturating_sub(1)).min(3);
        for y in 0..max {
            let a = self.row_values(y);
            let b = next.row_values(y);
            if a != b || a.iter().all(String::is_empty) {
                break;
            }
            if a.iter().any(|s| s.chars().any(char::is_alphabetic)) {
                alphabetic = true;
            }
            count += 1;
        }
        if !alphabetic {
            return 0;
        }
        while count > 0
            && next
                .cells
                .iter()
                .any(|c| c.row < count && c.row + c.rowspan > count)
        {
            count -= 1;
        }
        count
    }

    fn row_signature(&self, row: usize) -> Vec<u8> {
        self.cells
            .iter()
            .filter(|c| c.row == row)
            .fold(vec![0; self.columns], |mut v, c| {
                let t = c.text.trim();
                let numeric = t.chars().any(|ch| ch.is_ascii_digit())
                    && t.chars()
                        .all(|ch| ch.is_ascii_digit() || " .,%+-−()/".contains(ch));
                if c.column < v.len() {
                    v[c.column] = if t.is_empty() {
                        0
                    } else if numeric {
                        1
                    } else {
                        2
                    };
                }
                v
            })
    }

    /// Header matches, a continuation marker, or strong typed-column agreement
    /// are required, even when the layout positions look continuous.
    pub fn continuation(
        &self,
        next: &Self,
        explicit: bool,
        strong_geometry: bool,
    ) -> Option<MergeEvidence> {
        if self.columns != next.columns || self.columns < 2 || self.rows < 2 || next.rows == 0 {
            return None;
        }
        let repeated = self.repeated_headers(next);
        if repeated > 0 {
            return Some(MergeEvidence {
                repeated_headers: repeated,
                reason: "matching repeated header rows",
            });
        }
        if explicit {
            return Some(MergeEvidence {
                repeated_headers: 0,
                reason: "explicit continued-table caption",
            });
        }
        // Require mixed typed columns and informative alphabetic column headings.
        // Pure number grids are common in engineering exams and often unrelated.
        let header = self.row_signature(0);
        let tail = self.row_signature(self.rows - 1);
        let first = next.row_signature(0);
        let typed = tail.contains(&1) && tail.contains(&2);
        if strong_geometry
            && self.rows >= 3
            && next.rows >= 2
            && header.iter().filter(|&&x| x == 2).count() >= 2
            && typed
            && tail == first
        {
            return Some(MergeEvidence {
                repeated_headers: 0,
                reason: "aligned table edges and compatible column types",
            });
        }
        None
    }

    /// Merge an unambiguous split row with the same nonempty key, when
    /// complementary cells have no conflicting values.
    pub fn append(&mut self, next: &Self, repeated: usize) -> bool {
        let last = self.rows.saturating_sub(1);
        let mut repaired = false;
        let mut skip = repeated;
        if repeated < next.rows && self.columns == next.columns {
            let ordinary = |t: &Self, y| {
                t.cells
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.row <= y && y < c.row + c.rowspan)
                    .all(|(_, c)| c.row == y && c.rowspan == 1 && c.colspan == 1)
            };
            let a = self.row_values(last);
            let b = next.row_values(repeated);
            let compatible = !a[0].is_empty()
                && a[0] == b[0]
                && a.iter()
                    .zip(&b)
                    .all(|(a, b)| a.is_empty() || b.is_empty() || a == b)
                && a.iter().zip(&b).any(|(a, b)| a.is_empty() && !b.is_empty());
            if compatible && ordinary(self, last) && ordinary(next, repeated) {
                for cell in self
                    .cells
                    .iter_mut()
                    .filter(|c| c.row == last && c.text.trim().is_empty())
                {
                    if let Some(other) = next
                        .cells
                        .iter()
                        .find(|c| c.row == repeated && c.column == cell.column)
                    {
                        cell.text = other.text.clone();
                    }
                }
                skip += 1;
                repaired = true;
            }
        }
        let offset = self.rows;
        self.cells.extend(
            next.cells
                .iter()
                .filter(|c| c.row >= skip)
                .cloned()
                .map(|mut c| {
                    c.row = offset + c.row - skip;
                    c
                }),
        );
        self.rows += next.rows - skip;
        self.padded_cells += next.padded_cells;
        self.cells.sort_by_key(|c| (c.row, c.column));
        repaired
    }

    pub fn html(&self) -> String {
        let mut out = String::from("<table>\n");
        let mut cells = self.cells.iter().peekable();
        for y in 0..self.rows {
            out.push_str("<tr>");
            while let Some(cell) = cells.peek() {
                if cell.row != y {
                    break;
                }
                let c = cells.next().unwrap();
                let tag = if c.header { "th" } else { "td" };
                let text = escape_html(&c.text).replace('\n', "<br>");
                out.push_str(&format!(
                    "<{tag} colspan=\"{}\" rowspan=\"{}\">{text}</{tag}>",
                    c.colspan, c.rowspan
                ));
            }
            out.push_str("</tr>\n");
        }
        out.push_str("</table>");
        out
    }
}

pub fn canonical(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}
fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn parse_otsl(text: &str) -> Option<Table> {
    let tags = ["<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>"];
    let mut rest = text;
    let mut grid = vec![Vec::<(&str, &str)>::new()];
    while let Some((offset, tag)) = tags
        .iter()
        .filter_map(|&tag| rest.find(tag).map(|i| (i, tag)))
        .min_by_key(|x| x.0)
    {
        rest = &rest[offset + tag.len()..];
        let next = tags
            .iter()
            .filter_map(|tag| rest.find(tag))
            .min()
            .unwrap_or(rest.len());
        if tag == "<nl>" {
            grid.push(Vec::new());
        } else {
            grid.last_mut()?.push((tag, rest[..next].trim()));
        }
        rest = &rest[next..];
    }
    while grid.last().is_some_and(Vec::is_empty) {
        grid.pop();
    }
    let rows = grid.len();
    let columns = grid.iter().map(Vec::len).max()?;
    if columns == 0 || columns > 250 || rows > 10_000 {
        return None;
    }
    let mut cells = Vec::new();
    let kind = |y: usize, x: usize| grid.get(y).and_then(|r| r.get(x)).map(|c| c.0);
    for (y, row) in grid.iter().enumerate() {
        for (x, (tag, text)) in row.iter().enumerate() {
            if !matches!(*tag, "<fcel>" | "<ecel>") {
                continue;
            }
            let mut colspan = 1;
            while kind(y, x + colspan) == Some("<lcel>") {
                colspan += 1;
            }
            let mut rowspan = 1;
            while kind(y + rowspan, x) == Some("<ucel>")
                && (1..colspan)
                    .all(|dx| matches!(kind(y + rowspan, x + dx), Some("<xcel>" | "<ucel>")))
            {
                rowspan += 1;
            }
            cells.push(Cell {
                row: y,
                column: x,
                rowspan,
                colspan,
                text: (*text).to_owned(),
                header: false,
            });
        }
    }
    Some(Table {
        rows,
        columns,
        cells,
        padded_cells: 0,
    })
}

/// Parse an ordinary HTML table without executing model-supplied markup.
fn parse_html(text: &str) -> Option<Table> {
    let lower = text.to_ascii_lowercase();
    let mut pos = 0;
    let mut rows: Vec<Vec<(String, usize, usize, bool)>> = Vec::new();
    while let Some(offset) = lower[pos..].find("<tr") {
        let row_start = pos + offset;
        let start = row_start + lower[row_start..].find('>')? + 1;
        let end = start + lower[start..].find("</tr")?;
        let mut row = Vec::new();
        let mut at = start;
        while at < end {
            let next = ["<td", "<th"]
                .into_iter()
                .filter_map(|tag| lower[at..end].find(tag).map(|i| (at + i, tag)))
                .min_by_key(|x| x.0);
            let Some((cell_start, tag)) = next else { break };
            let open_end = cell_start + lower[cell_start..end].find('>')?;
            let closing = if tag == "<th" { "</th" } else { "</td" };
            let close = open_end + 1 + lower[open_end + 1..end].find(closing)?;
            let attrs = &lower[cell_start..open_end];
            let value = strip_markup(&text[open_end + 1..close]);
            row.push((
                value,
                attribute_span(attrs, "rowspan"),
                attribute_span(attrs, "colspan"),
                tag == "<th",
            ));
            at = close + closing.len();
        }
        if !row.is_empty() {
            rows.push(row);
        }
        pos = end + 4;
    }
    build_rows(rows)
}
fn attribute_span(attrs: &str, key: &str) -> usize {
    let Some(i) = attrs.find(key) else { return 1 };
    let tail = attrs[i + key.len()..].trim_start();
    let Some(tail) = tail.strip_prefix('=') else {
        return 1;
    };
    let n = tail
        .trim_start()
        .trim_start_matches(['\'', '"'])
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    n.parse::<usize>().unwrap_or(1).clamp(1, 100)
}
fn strip_markup(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        out.push_str(&rest[..i]);
        let Some(end) = rest[i..].find('>') else {
            out.push_str(&rest[i..]);
            return out;
        };
        let tag = &rest[i..i + end + 1];
        if tag.to_ascii_lowercase().starts_with("<br") {
            out.push('\n');
        }
        rest = &rest[i + end + 1..];
    }
    out.push_str(rest);
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .trim()
        .to_owned()
}
fn build_rows(rows: Vec<Vec<(String, usize, usize, bool)>>) -> Option<Table> {
    if rows.is_empty() || rows.len() > 10_000 {
        return None;
    }
    let row_count = rows.len();
    let mut cells: Vec<Cell> = Vec::new();
    let mut columns = 0;
    for (y, row) in rows.into_iter().enumerate() {
        let mut x = 0;
        for (text, rowspan, colspan, header) in row {
            let occupied = |x: usize, cols: usize| {
                cells.iter().any(|c| {
                    c.row <= y
                        && y < c.row + c.rowspan
                        && c.column < x + cols
                        && x < c.column + c.colspan
                })
            };
            while occupied(x, colspan) {
                x += 1;
                if x + colspan > 250 {
                    return None;
                }
            }
            if x + colspan > 250 {
                return None;
            }
            let rowspan = rowspan.min(row_count - y);
            cells.push(Cell {
                row: y,
                column: x,
                rowspan,
                colspan,
                text,
                header,
            });
            x += colspan;
            columns = columns.max(x);
        }
    }
    Some(Table {
        rows: row_count,
        columns,
        cells,
        padded_cells: 0,
    })
}
fn parse_delimited(text: &str) -> Option<Table> {
    let mut rows = Vec::new();
    let mut header_rule = false;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let line = line.trim();
        let cols: Vec<String> = if line.contains('|') {
            line.trim_matches('|')
                .split('|')
                .map(|s| s.trim().to_owned())
                .collect()
        } else if line.contains('\t') {
            line.split('\t').map(|s| s.trim().to_owned()).collect()
        } else {
            // Only accept explicit columns with a run of at least two spaces.
            line.split("  ")
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_owned())
                .collect()
        };
        if cols.len() < 2 {
            return None;
        }
        if cols
            .iter()
            .all(|s| !s.is_empty() && s.chars().all(|c| "-:".contains(c)))
        {
            header_rule = true;
            continue;
        }
        rows.push(cols);
    }
    if rows.len() < 2 {
        return None;
    }
    let width = rows.iter().map(Vec::len).max()?;
    if width > 250 || rows.iter().any(|r| r.len() + 1 < width) {
        return None;
    }
    build_rows(
        rows.into_iter()
            .enumerate()
            .map(|(i, r)| {
                r.into_iter()
                    .map(|s| (s, 1, 1, i == 0 && header_rule))
                    .collect()
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_headers_and_missing_cells() {
        let mut a = Table::parse("<fcel>Item<fcel>Qty<nl><fcel>A<fcel>2<nl><fcel>B<nl>").unwrap();
        let b = Table::parse("<fcel>Item<fcel>Qty<nl><fcel>C<fcel>3<nl>").unwrap();
        assert_eq!(a.padded_cells, 1);
        let evidence = a.continuation(&b, false, true).unwrap();
        assert_eq!(evidence.repeated_headers, 1);
        a.append(&b, 1);
        assert_eq!((a.rows, a.columns), (4, 2));
        assert_eq!(a.html().matches(">Item<").count(), 1);
        assert!(a.html().contains(">C<"));
    }
    #[test]
    fn span_placeholders_are_preserved() {
        let t = Table::parse("<fcel>Title<lcel><nl><fcel>A<fcel>B<nl><fcel>C<lcel><nl>").unwrap();
        assert_eq!(t.cells[0].colspan, 2);
        assert_eq!(t.columns, 2);
        assert_eq!(t.padded_cells, 0);
    }
    #[test]
    fn unrelated_numeric_grids_are_not_continuations() {
        let a = Table::parse("| 1 | 2 |\n| 3 | 4 |").unwrap();
        let b = Table::parse("| 1 | 2 |\n| 5 | 6 |").unwrap();
        assert!(a.continuation(&b, false, true).is_none());
    }
    #[test]
    fn html_rowspan_and_header_merge() {
        let t = Table::parse(
            "<table><tr><th rowspan='2'>A</th><th>B</th></tr><tr><td>C</td></tr></table>",
        )
        .unwrap();
        assert_eq!(t.columns, 2);
        assert_eq!(t.cells[0].rowspan, 2);
        assert_eq!(t.padded_cells, 0);
    }
}
