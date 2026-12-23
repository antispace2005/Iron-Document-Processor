//! Feature schemas from PaddleX 3.8: paragraph_pair_features,
//! paragraph_runtime_features, enumeration_features, graphic_components,
//! table_graph, table_features_v2 and column_alignment (Apache-2.0).
//! Iron has no Paddle visual-line estimates or split/source annotations;
//! their absent values use the official runtime's zero defaults.
use super::{DocumentBlock, Table, area, intersects};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

macro_rules! re {
    ($pattern:literal) => {{
        static REGEX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        REGEX.get_or_init(|| regex::Regex::new($pattern).unwrap())
    }};
}
fn flag(v: bool) -> f64 {
    if v { 1. } else { 0. }
}
fn len(s: &str) -> f64 {
    s.chars().count() as f64
}
fn count(s: &str, test: impl Fn(char) -> bool) -> f64 {
    s.chars().filter(|&c| test(c)).count() as f64
}
fn digit(c: char) -> bool {
    c.is_numeric()
}
fn cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}
fn width(b: [f64; 4]) -> f64 {
    b[2] - b[0]
}
fn height(b: [f64; 4]) -> f64 {
    b[3] - b[1]
}
fn bbox(b: &DocumentBlock) -> [f64; 4] {
    b.first().normalized_bbox
}
fn norm(s: &str) -> String {
    s.nfkc()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}
fn stripped(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase()
}
fn union(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}
pub const VISUAL: &[&str] = &["image", "chart", "seal", "header_image", "footer_image"];
const GRAPHIC_LABELS: &[&str] = &[
    "chart",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "header",
    "header_image",
    "image",
    "paragraph_title",
    "seal",
    "text",
];
const GRAPHIC_TEXT: &[&str] = &[
    "text",
    "doc_title",
    "paragraph_title",
    "header",
    "footer",
    "figure_title",
];
fn graphic_node(b: &DocumentBlock) -> Vec<f64> {
    let a = bbox(b);
    let s = b.text.trim();
    let n = len(s).max(1.);
    let mut x=vec![a[0],a[1],a[2],a[3],width(a),height(a),area(a),n.ln_1p(),count(s,|c| c=='\n'),count(s,digit)/n,count(s,char::is_uppercase)/n,count(s,cjk)/n,
        flag(re!(r"(?i)[。;；!?！？]|\b(?:report|annual|year|chapter)\b|年度|报告|報告|第.{1,4}[章節节]").is_match(s))];
    x.extend(GRAPHIC_LABELS.iter().map(|&l| flag(b.label == l)));
    x
}
pub fn graphic(
    blocks: &[DocumentBlock],
    i: usize,
    j: usize,
    pages: usize,
    first_page: usize,
) -> Option<Vec<f64>> {
    let (a, b) = (&blocks[i], &blocks[j]);
    if a.first().page != b.first().page {
        return None;
    }
    let eligible = |v: &DocumentBlock| {
        VISUAL.contains(&v.label.as_str())
            || (GRAPHIC_TEXT.contains(&v.label.as_str())
                && (1. ..=120.).contains(&len(v.text.trim())))
    };
    if !(eligible(a)
        && eligible(b)
        && (VISUAL.contains(&a.label.as_str()) || VISUAL.contains(&b.label.as_str())))
    {
        return None;
    }
    let (aa, bb) = (bbox(a), bbox(b));
    let u = union(aa, bb);
    let xd = (aa[0].max(bb[0]) - aa[2].min(bb[2])).max(0.);
    let yd = (aa[1].max(bb[1]) - aa[3].min(bb[3])).max(0.);
    if xd.hypot(yd) > 0.075 || area(u) > 0.55 {
        return None;
    }
    let local: Vec<_> = blocks
        .iter()
        .filter(|v| v.first().page == a.first().page)
        .collect();
    let pi = a.first().page - first_page;
    let mut x = graphic_node(a);
    x.extend(graphic_node(b));
    x.extend([
        local.len() as f64,
        local
            .iter()
            .filter(|v| VISUAL.contains(&v.label.as_str()))
            .count() as f64,
        local.iter().filter(|v| v.label == "table").count() as f64,
        local.iter().filter(|v| v.label == "figure_title").count() as f64,
        local.iter().filter(|v| len(&v.text) > 120.).count() as f64,
        flag(pi == 0),
        flag(pi < 3),
        (pages as f64).ln_1p(),
    ]);
    let inside = local
        .iter()
        .filter(|v| {
            matches!(v.label.as_str(), "table" | "figure_title") && intersects(u, bbox(v)) > 0.
        })
        .count();
    let (aw, ah, bw, bh) = (width(aa), height(aa), width(bb), height(bb));
    x.extend([
        xd,
        yd,
        (aa[2].min(bb[2]) - aa[0].max(bb[0])).max(0.) / aw.min(bw).max(0.001),
        (aa[3].min(bb[3]) - aa[1].max(bb[1])).max(0.) / ah.min(bh).max(0.001),
        aw / bw.max(0.001),
        ah / bh.max(0.001),
        area(u),
        area(u) / (area(aa) + area(bb)).max(0.0001),
        inside as f64,
        i.abs_diff(j) as f64,
        ((aa[0] + aa[2] - bb[0] - bb[2]) / 2.).abs(),
        ((aa[1] + aa[3] - bb[1] - bb[3]) / 2.).abs(),
    ]);
    Some(x)
}

const PARA_LABELS: &[&str] = &[
    "text",
    "abstract",
    "reference_content",
    "vertical_text",
    "content",
    "algorithm",
    "code",
    "code_txt",
    "doc_title",
    "paragraph_title",
];
fn paragraph_node(b: &DocumentBlock, blocks: &[DocumentBlock]) -> Vec<f64> {
    let a = bbox(b);
    let s = b.text.trim();
    let n = len(s).max(1.);
    let w = width(a).max(0.001);
    let h = height(a).max(0.001);
    let nletters = count(s, |c| c.is_ascii_alphabetic());
    let mut widths: Vec<_> = blocks
        .iter()
        .filter(|v| {
            v.first().page == b.first().page
                && v.label == "text"
                && len(&v.text) >= 100.
                && width(bbox(v)) > 0.25
                && (bbox(v)[0] - a[0]).abs() < 0.06
        })
        .map(|v| width(bbox(v)))
        .collect();
    widths.sort_by(f64::total_cmp);
    let frac = if widths.is_empty() {
        1.
    } else {
        let k = widths.len() / 2;
        width(a)
            / if widths.len() % 2 == 0 {
                (widths[k - 1] + widths[k]) / 2.
            } else {
                widths[k]
            }
    };
    let mut x=vec![n.ln_1p(),n,count(s,|c|c=='\n')+1.,re!(r"[A-Za-z]+").find_iter(s).count() as f64,
        count(s,digit)/n,count(s,cjk)/n,nletters/n,count(s,|c|c.is_ascii_uppercase())/nletters.max(1.),count(s,|c|".，,。;；:：!！?？".contains(c))/n,
        w,h,w*h,w/h,frac,h/(n*h/w).sqrt().max(1.),
        flag(re!(r"\+?\d[\d ()-]{7,}\d").is_match(s)),flag(re!(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}").is_match(s)),
        flag(re!(r"^\s*(?:\d+[.)、]|[•●▪\-]|[（(][一二三四五六七八九十\d]+[）)])").is_match(s)),
        flag(re!(r"^[a-z]").is_match(s)),flag(re!(r"^[A-Z]").is_match(s)),flag(re!(r"^\d").is_match(s)),flag(re!(r"^[,;，；）)]").is_match(s)),
        flag(re!(r#"[。.!?！？][”’"')）]*$"#).is_match(s)),flag(s.ends_with([':', '：'])),flag(s.ends_with(['-',',','，',';','；'])),
        count(s,|c|"（(".contains(c))-count(s,|c|"）)".contains(c)),
        flag(re!(r"(?i)\b(?:Phone|Fax|Email|Tel|Address|Contact)\b|电话|传真|邮箱|地址|联系人|主编|总监").is_match(s))];
    x.extend(a);
    x.extend(PARA_LABELS.iter().map(|&l| flag(b.label == l)));
    x
}
fn cnint(s: &str) -> i32 {
    let (mut v, mut cur) = (0, 0);
    for c in s.chars() {
        match c {
            '十' => {
                v += cur.max(1) * 10;
                cur = 0
            }
            '百' => {
                v += cur.max(1) * 100;
                cur = 0
            }
            _ => {
                cur = "零一二三四五六七八九"
                    .chars()
                    .position(|d| d == c)
                    .unwrap_or(0) as i32
            }
        }
    }
    v + cur
}
fn marker(text: &str) -> Option<(usize, i32)> {
    let raw = text.trim_start();
    let first = raw.chars().next()?;
    if let Some(i) = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳".chars().position(|c| c == first)
    {
        return Some((0, i as i32 + 1));
    }
    let s: String = raw.nfkc().collect();
    if "•●▪■□◆◇►▶➢✓✔·○◦▫".contains(first) || re!(r"^[-–—*]\s").is_match(&s)
    {
        return Some((1, 0));
    }
    if let Some(m) = re!(r"^第([一二三四五六七八九十百零〇两\d]+)[条條款项項章节節]").captures(&s)
    {
        return Some((2, m[1].parse().unwrap_or_else(|_| cnint(&m[1]))));
    }
    if let Some(m) = re!(r"^[(（]([一二三四五六七八九十百零〇两]{1,3})[)）]").captures(&s)
    {
        return Some((3, cnint(&m[1])));
    }
    if let Some(m) = re!(r"^([一二三四五六七八九十百零〇两]{1,3})[、.]").captures(&s)
    {
        return Some((4, cnint(&m[1])));
    }
    if let Some(m) = re!(r"^\((\d{1,3})\)").captures(&s) {
        return Some((5, m[1].parse().unwrap_or(0)));
    }
    if let Some(m) = re!(r"^(\d{1,3})[.)、](?:[^\d]|$)").captures(&s) {
        return Some((6, m[1].parse().unwrap_or(0)));
    }
    const ROMAN: [&str; 12] = [
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii",
    ];
    for (family, mat) in [
        (7, re!(r"(?i)^\(([ivx]{1,4})\)\s").captures(&s)),
        (8, re!(r"(?i)^([ivx]{1,4})[.)]\s").captures(&s)),
    ] {
        if let Some(m) = mat {
            if let Some(i) = ROMAN.iter().position(|v| *v == m[1].to_lowercase()) {
                return Some((family, i as i32 + 1));
            }
        }
    }
    for (family, mat) in [
        (9, re!(r"^\(([a-zA-Z])\)\s?").captures(&s)),
        (10, re!(r"^([a-zA-Z])[.)]\s").captures(&s)),
    ] {
        if let Some(m) = mat {
            return Some((
                family,
                (m[1].as_bytes()[0].to_ascii_lowercase() - b'a' + 1) as i32,
            ));
        }
    }
    None
}
fn enumeration(a: &str, b: &str) -> Vec<f64> {
    let (fa, fb) = (marker(a), marker(b));
    let same = fa.zip(fb).is_some_and(|(a, b)| a.0 == b.0);
    let mut x = vec![
        flag(fa.is_some()),
        flag(fb.is_some()),
        flag(same),
        flag(same && fa.unwrap().1 + 1 == fb.unwrap().1),
        flag(fb.is_some_and(|v| v.1 == 1)),
        flag(same && fa.unwrap().0 == 1),
    ];
    x.extend((0..11).map(|f| flag(fb.is_some_and(|v| v.0 == f))));
    let lines: Vec<_> = a.lines().filter(|s| !s.trim().is_empty()).collect();
    let last = lines.last().and_then(|s| marker(s));
    x.extend([
        flag(last.is_some()),
        flag(last.zip(fb).is_some_and(|(a, b)| a.0 == b.0)),
        lines.iter().filter(|s| marker(s).is_some()).count() as f64,
    ]);
    x
}
pub fn paragraph(blocks: &[DocumentBlock], i: usize, j: usize) -> Vec<f64> {
    let (a, b) = (&blocks[i], &blocks[j]);
    let (aa, bb) = (bbox(a), bbox(b));
    let (af, bf) = (paragraph_node(a, blocks), paragraph_node(b, blocks));
    let mut x = af.clone();
    x.extend(&bf);
    x.extend(af.iter().zip(&bf).map(|(a, b)| b - a));
    let ind = |k: usize| {
        blocks[..k]
            .iter()
            .filter(|v| {
                v.first().page == blocks[k].first().page
                    && PARA_LABELS.contains(&v.label.as_str())
                    && !v.text.trim().is_empty()
            })
            .count() as f64
    };
    x.extend([
        (b.first().page - a.first().page) as f64,
        ind(j) - ind(i),
        bb[1] - aa[3],
        bb[0] - aa[0],
        bb[2] - aa[2],
        aa[2].min(bb[2]) - aa[0].max(bb[0]),
        aa[3].min(bb[3]) - aa[1].max(bb[1]),
        (width(bb) - width(aa)).abs(),
        width(bb) / width(aa).max(0.001),
        flag(a.label == b.label),
        flag(a.text.trim_end().ends_with('-') && re!(r"^[a-z]").is_match(b.text.trim_start())),
    ]);
    x.extend([0.; 29]); // no split provenance or visual-line estimates in Iron's input
    x.extend(enumeration(&a.text, &b.text));
    x.push(flag(a.first().page == b.first().page));
    x
}

// Table model input contains a 106-feature base and 41 structural features.
fn rows(t: &Table) -> Vec<Vec<&str>> {
    (0..t.rows)
        .map(|r| {
            t.cells
                .iter()
                .filter(|c| c.row == r)
                .map(|c| c.text.trim())
                .collect()
        })
        .collect()
}
fn scalar_stats(vals: &[&str]) -> Vec<f64> {
    let n = vals.len().max(1) as f64;
    let s = vals.concat();
    let l = len(&s).max(1.);
    vec![
        vals.iter().filter(|v| v.is_empty()).count() as f64 / n,
        vals.iter()
            .filter(|v| re!(r"^[\d.,%()（）+−\-\s]+$").is_match(v))
            .count() as f64
            / n,
        count(&s, digit) / l,
        count(&s, char::is_alphabetic) / l,
        vals.iter().filter(|v| len(v) > 30.).count() as f64 / n,
        (len(&s) / n).ln_1p(),
    ]
}
fn summary(t: &Table, r: &[Vec<&str>]) -> Vec<f64> {
    let n = t.cells.len().max(1) as f64;
    let mut x = vec![
        t.columns as f64,
        (t.rows as f64).ln_1p(),
        (t.cells.len() as f64).ln_1p(),
        t.cells.iter().filter(|v| v.rowspan > 1).count() as f64 / n,
        t.cells.iter().filter(|v| v.colspan > 1).count() as f64 / n,
    ];
    x.extend(scalar_stats(
        &r.iter().flatten().copied().collect::<Vec<_>>(),
    ));
    x.extend(scalar_stats(r.first().map(Vec::as_slice).unwrap_or(&[])));
    x.extend(scalar_stats(r.last().map(Vec::as_slice).unwrap_or(&[])));
    x
}
fn kind(s: &str) -> usize {
    let s = stripped(s);
    if s.is_empty() {
        0
    } else if re!(r"^[\d.,，%％()（）+−\-—/]+$").is_match(&s) {
        if s.contains(['%', '％']) { 2 } else { 1 }
    } else if ["y", "n", "yes", "no", "是", "否"].contains(&s.as_str()) {
        3
    } else if len(&s) < 35. {
        4
    } else {
        5
    }
}
fn profiles(t: &Table) -> Vec<[f64; 7]> {
    let mut x = vec![[0.; 7]; t.columns];
    for c in &t.cells {
        if c.row >= t.rows.saturating_sub(25) && c.colspan == 1 && c.column < t.columns {
            x[c.column][kind(&c.text)] += 1.;
            x[c.column][6] += len(&c.text).ln_1p()
        }
    }
    for v in &mut x {
        let n = v[..6].iter().sum::<f64>().max(1.);
        for x in &mut v[..6] {
            *x /= n
        }
        v[6] /= n * 5.;
    }
    x
}
fn align(a: &Table, b: &Table) -> [f64; 2] {
    let (x, y) = (profiles(a), profiles(b));
    let (n, m) = (x.len(), y.len());
    if n.min(m) < 1 || n.max(m) > 25 {
        return [2., 0.];
    }
    let mut dp = vec![vec![(f64::INFINITY, 0usize); m + 1]; n + 1];
    dp[0][0] = (0., 0);
    for i in 0..=n {
        for j in 0..=m {
            let (d, k) = dp[i][j];
            if i < n && j < m {
                let mut c = x[i]
                    .iter()
                    .zip(y[j])
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>()
                    * 0.5;
                if x[i][0] > 0.9 || y[j][0] > 0.9 {
                    c *= 0.4
                }
                if d + c < dp[i + 1][j + 1].0 {
                    dp[i + 1][j + 1] = (d + c, k + 1)
                }
            }
            if i < n && d + 0.65 < dp[i + 1][j].0 {
                dp[i + 1][j] = (d + 0.65, k)
            }
            if j < m && d + 0.65 < dp[i][j + 1].0 {
                dp[i][j + 1] = (d + 0.65, k)
            }
        }
    }
    [
        dp[n][m].0 / n.max(m) as f64,
        dp[n][m].1 as f64 / n.max(m) as f64,
    ]
}
// difflib.SequenceMatcher ratio, including its default popular-element filter.
fn similarity(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.;
    }
    let (a, b): (Vec<_>, Vec<_>) = (a.chars().collect(), b.chars().collect());
    if a.is_empty() || b.is_empty() {
        return 0.;
    }
    let mut positions = HashMap::<char, Vec<usize>>::new();
    for (j, &c) in b.iter().enumerate() {
        positions.entry(c).or_default().push(j)
    }
    if b.len() >= 200 {
        positions.retain(|_, v| v.len() <= b.len() / 100 + 1)
    }
    let mut ranges = vec![(0, a.len(), 0, b.len())];
    let mut total = 0;
    while let Some((alo, ahi, blo, bhi)) = ranges.pop() {
        let (mut ai, mut bj, mut best) = (alo, blo, 0);
        let mut prev = HashMap::<usize, usize>::new();
        for i in alo..ahi {
            let mut next = HashMap::new();
            if let Some(js) = positions.get(&a[i]) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let n = prev.get(&j.wrapping_sub(1)).copied().unwrap_or(0) + 1;
                    next.insert(j, n);
                    if n > best {
                        ai = i + 1 - n;
                        bj = j + 1 - n;
                        best = n
                    }
                }
            }
            prev = next
        }
        while ai > alo && bj > blo && a[ai - 1] == b[bj - 1] {
            ai -= 1;
            bj -= 1;
            best += 1
        }
        while ai + best < ahi && bj + best < bhi && a[ai + best] == b[bj + best] {
            best += 1
        }
        if best > 0 {
            total += best;
            if alo < ai && blo < bj {
                ranges.push((alo, ai, blo, bj))
            }
            if ai + best < ahi && bj + best < bhi {
                ranges.push((ai + best, ahi, bj + best, bhi))
            }
        }
    }
    2. * total as f64 / (a.len() + b.len()) as f64
}
fn quantile(mut x: Vec<f64>, q: f64, default: f64) -> f64 {
    if x.is_empty() {
        return default;
    }
    x.sort_by(f64::total_cmp);
    let i = (x.len() - 1) as f64 * q;
    let k = i.floor() as usize;
    x[k] + (x[i.ceil() as usize] - x[k]) * (i - k as f64)
}
const SKIP: &[&str] = &[
    "header",
    "header_image",
    "footer",
    "footer_image",
    "number",
    "footnote",
    "aside_text",
    "vision_footnote",
    "formula_number",
];
fn relevant(b: &DocumentBlock) -> bool {
    !SKIP.contains(&b.label.as_str()) && !b.text.trim().is_empty()
}
fn table_context(blocks: &[DocumentBlock], i: usize) -> String {
    let page = blocks[i].first().page;
    let prev: Vec<_> = blocks[..i]
        .iter()
        .rev()
        .filter(|b| b.first().page == page && relevant(b))
        .take(2)
        .collect();
    let s = prev
        .iter()
        .rev()
        .map(|v| v.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    s.chars()
        .rev()
        .take(600)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}
fn caption(blocks: &[DocumentBlock], i: usize) -> String {
    let page = blocks[i].first().page;
    blocks[..i].iter().rev().filter(|b|b.first().page==page&&relevant(b)).take(3).find_map(|b|re!(r"(?i)^\s*(?:table|tab\.?|表)\s*([A-Za-z]?\d+(?:[.\-－—]\d+)*|[一二三四五六七八九十]+)").captures(&b.text).map(|m|norm(&m[1]))).unwrap_or_default()
}
fn head(r: &[Vec<&str>]) -> String {
    norm(&r.iter().flatten().copied().collect::<Vec<_>>().join(" "))
        .chars()
        .take(600)
        .collect()
}
fn row_stats(row: &[&str]) -> Vec<f64> {
    let n = row.len().max(1) as f64;
    let mut x = vec![0.; 7];
    for s in row {
        x[kind(s)] += 1.;
        x[6] += len(s)
    }
    for v in &mut x[..6] {
        *v /= n
    }
    x[6] = (x[6] / n).ln_1p();
    x
}
fn numbers(r: &[Vec<&str>]) -> Vec<f64> {
    r.iter()
        .filter_map(|row| {
            let s = row.first()?;
            if re!(r"^\s*\d{1,5}[.)、．]?\s*$").is_match(s) {
                s.chars()
                    .filter(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .parse()
                    .ok()
            } else {
                None
            }
        })
        .collect()
}
fn tokens(r: &[Vec<&str>]) -> HashSet<String> {
    let s = r
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    re!(r"[a-z]{2,}|[\u{4e00}-\u{9fff}]+")
        .find_iter(&s)
        .map(|v| v.as_str().to_owned())
        .collect()
}
fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
}
pub fn table(blocks: &[DocumentBlock], i: usize, j: usize) -> Vec<f64> {
    let (a, b) = (&blocks[i], &blocks[j]);
    let (ta, tb) = (a.table.as_ref().unwrap(), b.table.as_ref().unwrap());
    let (ra, rb) = (rows(ta), rows(tb));
    let (aa, bb) = (bbox(a), bbox(b));
    let (wa, wb) = (width(aa), width(bb));
    let tables = |k: usize| {
        blocks
            .iter()
            .enumerate()
            .filter(|(_, v)| v.first().page == blocks[k].first().page && v.table.is_some())
            .map(|(k, _)| k)
            .collect::<Vec<_>>()
    };
    let (at, bt) = (tables(i), tables(j));
    let (arank, brank) = (
        at.iter().position(|&k| k == i).unwrap(),
        bt.iter().position(|&k| k == j).unwrap(),
    );
    let intervening = blocks[i + 1..j]
        .iter()
        .filter(|v| v.table.is_some())
        .count();
    let between: Vec<_> = blocks[i + 1..j]
        .iter()
        .filter(|v| {
            relevant(v) && (v.first().page == a.first().page || v.first().page == b.first().page)
        })
        .collect();
    let titles = between
        .iter()
        .filter(|v| {
            matches!(
                v.label.as_str(),
                "doc_title" | "paragraph_title" | "figure_title"
            )
        })
        .count();
    let bodies: Vec<_> = between
        .iter()
        .filter(|v| matches!(v.label.as_str(), "text" | "content" | "abstract"))
        .collect();
    let (ca, cb) = (caption(blocks, i), caption(blocks, j));
    let (ctxa, ctxb) = (table_context(blocks, i), table_context(blocks, j));
    let continued = re!(
        r"(?i)续表|續表|接上表|[（(]续[）)]|\bcontinued\s*(?:[）)]|$)|\bcont[’']?d\s*(?:[）)]|$)"
    )
    .is_match(&ctxb);
    let mut x = vec![
        (b.first().page - a.first().page) as f64,
        intervening as f64,
        aa[1],
        aa[3],
        bb[1],
        bb[3],
        wa,
        wb,
        (wa - wb).abs() / wa.max(wb).max(0.01),
        (aa[0] - bb[0]).abs(),
        (aa[2] - bb[2]).abs(),
        aa[2].min(bb[2]) - aa[0].max(bb[0]),
        flag(arank + 1 == at.len()),
        flag(brank == 0),
        at.len() as f64,
        bt.len() as f64,
        arank as f64,
        brank as f64,
        titles as f64,
        bodies.len() as f64,
        bodies.iter().map(|v| len(&v.text)).sum::<f64>().ln_1p(),
        0.,
        flag(continued),
        flag(!ca.is_empty()),
        flag(!cb.is_empty()),
        flag(!ca.is_empty() && ca == cb),
        flag(!ca.is_empty() && !cb.is_empty() && ca != cb),
    ];
    let (ha, hb) = (
        ra[0].iter().map(|s| norm(s)).collect::<Vec<_>>(),
        rb[0].iter().map(|s| norm(s)).collect::<Vec<_>>(),
    );
    let n = ha.len().max(hb.len()).max(1) as f64;
    let equal = ha.iter().zip(&hb).filter(|(a, b)| a == b).count() as f64 / n;
    let hs = ha
        .iter()
        .zip(&hb)
        .map(|(a, b)| similarity(a, b))
        .sum::<f64>()
        / n;
    let conflict = ha
        .iter()
        .zip(&hb)
        .filter(|(a, b)| a != b && a.chars().any(digit) && b.chars().any(digit))
        .count() as f64
        / n;
    let repeat = ra
        .iter()
        .zip(&rb)
        .take(5)
        .take_while(|(a, b)| a.iter().map(|s| norm(s)).eq(b.iter().map(|s| norm(s))))
        .count();
    let (ac, bc) = (ta.columns, tb.columns);
    let (ah, bh) = (head(&ra[..ra.len().min(2)]), head(&rb[..rb.len().min(2)]));
    let tail = head(&ra[ra.len().saturating_sub(2)..]);
    x.extend([
        ac.abs_diff(bc) as f64,
        ac.min(bc) as f64 / ac.max(bc) as f64,
        repeat as f64,
        equal,
        hs,
        conflict,
        similarity(&ah, &bh),
        similarity(&tail, &bh),
        similarity(&norm(&ctxa), &norm(&ctxb)),
        ha.len().abs_diff(hb.len()) as f64,
    ]);
    let (sa, sb) = (summary(ta, &ra), summary(tb, &rb));
    x.extend(&sa);
    x.extend(&sb);
    x.extend(sa.iter().zip(&sb).map(|(a, b)| (a - b).abs()));
    let mut bypage = HashMap::<usize, (f64, f64)>::new();
    for v in blocks.iter().filter(|b| relevant(b)) {
        let r = bbox(v);
        let p = bypage.entry(v.first().page).or_insert((1., 0.));
        p.0 = p.0.min(r[1]);
        p.1 = p.1.max(r[3])
    }
    let top = quantile(bypage.values().map(|v| v.0).collect(), 0.25, 0.1);
    let bottom = quantile(bypage.values().map(|v| v.1).collect(), 0.75, 0.9);
    let span = (bottom - top).max(0.2);
    x.extend([
        (bottom - aa[3]) / span,
        (bb[1] - top) / span,
        height(aa) / span,
        height(bb) / span,
    ]);
    let (last, first) = (ra.last().unwrap(), rb.first().unwrap());
    let n = last.len().max(first.len()).max(1) as f64;
    let total = last
        .first()
        .is_some_and(|s| re!(r"(?i)(?:合计|合計|总计|總計|grand total|^total)\s*$").is_match(s));
    let lower = first
        .first()
        .is_some_and(|s| re!(r"^[a-z，,）)]").is_match(s));
    let stop = last
        .first()
        .is_some_and(|s| re!(r"[。.!?！？]$").is_match(s));
    let cn_item = |r: &[Vec<&str>]| {
        r.iter().any(|v| {
            v.first()
                .is_some_and(|s| re!(r"^\s*[（(]?[一二三四五六七八九十]+[、．.）)]").is_match(s))
        })
    };
    x.extend([
        last.iter()
            .zip(first)
            .filter(|(a, b)| a.trim().is_empty() && b.trim().is_empty())
            .count() as f64
            / n,
        last.iter()
            .zip(first)
            .filter(|(a, b)| a.trim().is_empty() != b.trim().is_empty())
            .count() as f64
            / n,
        flag(total),
        flag(lower),
        flag(stop),
        flag(cn_item(&ra)),
        flag(cn_item(&rb)),
    ]);
    let (va, vb) = (numbers(&ra), numbers(&rb));
    x.extend([
        va.len() as f64 / ra.len() as f64,
        vb.len() as f64 / rb.len() as f64,
        flag(!va.is_empty() && !vb.is_empty()),
    ]);
    if let Some((&a, &b)) = va.last().zip(vb.first()) {
        x.extend([
            flag(a + 1. == b),
            flag(b <= a),
            (b - a).abs().ln_1p().copysign(b - a),
        ])
    } else {
        x.extend([0.; 3])
    }
    x.extend(align(ta, tb));
    let (at, bt, xt) = (
        tokens(&ra[..ra.len().min(2)]),
        tokens(&rb[..rb.len().min(2)]),
        tokens(&ra[ra.len().saturating_sub(2)..]),
    );
    x.extend([jaccard(&at, &bt), jaccard(&xt, &bt)]);
    for i in 0..3 {
        let a = ra.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let b = rb.get(i).map(Vec::as_slice).unwrap_or(&[]);
        x.extend([
            flag(a.len() == b.len()),
            a.iter()
                .zip(b)
                .filter(|(a, b)| stripped(a) == stripped(b))
                .count() as f64
                / a.len().max(b.len()).max(1) as f64,
        ])
    }
    x.extend(row_stats(last));
    x.extend(row_stats(first));
    x
}
