//! Document-level reconstruction after region recognition. Geometry, text and
//! table structure provide conservative, inspectable continuation decisions.
pub mod classifiers;
mod features;
mod table;
mod text;

use crate::document_regions::{RecognizedRegion, Route};
use anyhow::{Result, ensure};
use classifiers::ReconstructionClassifiers;
use image::RgbImage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

pub use table::{Cell, Table};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PostprocessOptions {
    pub merge_tables: bool,
    pub reconnect_paragraphs: bool,
    pub group_graphics: bool,
    pub remove_decorative_noise: bool,
    pub repair_formatting: bool,
}
impl Default for PostprocessOptions {
    fn default() -> Self {
        Self {
            merge_tables: true,
            reconnect_paragraphs: true,
            group_graphics: true,
            remove_decorative_noise: true,
            repair_formatting: true,
        }
    }
}

pub struct PageInput {
    pub page: usize,
    pub width: u32,
    pub height: u32,
    pub regions: Vec<RecognizedRegion>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceRegion {
    pub page: usize,
    pub id: usize,
    pub label: String,
    pub bbox: [f64; 4],
    pub normalized_bbox: [f64; 4],
    pub crop: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentBlock {
    pub label: String,
    pub route: Route,
    pub text: String,
    pub crop: Option<String>,
    pub sources: Vec<SourceRegion>,
    pub table: Option<Table>,
    pub related: Vec<DocumentBlock>,
    pub truncated: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReconstructionEvent {
    pub kind: String,
    pub detail: String,
    pub sources: Vec<SourceRegion>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ReconstructedPage {
    pub page: usize,
    pub blocks: Vec<DocumentBlock>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ReconstructedDocument {
    pub pages: Vec<ReconstructedPage>,
    pub events: Vec<ReconstructionEvent>,
    #[serde(default)]
    pub classifier_decisions: Vec<ClassifierDecision>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ClassifierDecision {
    pub family: String,
    pub probability: f64,
    pub threshold: f64,
    pub sources: Vec<SourceRegion>,
}
type PairKey = (usize, usize, usize, usize);
fn pair_key(a: &SourceRegion, b: &SourceRegion) -> PairKey {
    (a.page, a.id, b.page, b.id)
}
type Scores = HashMap<PairKey, f64>;
fn record_score(
    scores: &mut Scores,
    decisions: &mut Vec<ClassifierDecision>,
    family: &str,
    a: &DocumentBlock,
    b: &DocumentBlock,
    probability: f64,
    threshold: f64,
) {
    scores.insert(pair_key(a.first(), b.first()), probability);
    decisions.push(ClassifierDecision {
        family: family.into(),
        probability,
        threshold,
        sources: vec![a.first().clone(), b.first().clone()],
    });
}
fn model_scores(
    blocks: &[DocumentBlock],
    models: &ReconstructionClassifiers,
    options: PostprocessOptions,
    pages: usize,
    first_page: usize,
) -> (Scores, Scores, Scores, Vec<ClassifierDecision>) {
    let (mut table, mut paragraph, mut graphic) = (Scores::new(), Scores::new(), Scores::new());
    let mut decisions = Vec::new();
    for (i, a) in blocks.iter().enumerate() {
        for (j, b) in blocks.iter().enumerate().skip(i + 1) {
            if b.first().page > a.first().page.saturating_add(1) {
                break;
            }
            if options.merge_tables
                && a.first().page + 1 == b.first().page
                && a.table.is_some()
                && b.table.is_some()
            {
                let p = models.table.probability(&features::table(blocks, i, j));
                record_score(&mut table, &mut decisions, "table", a, b, p, 0.5);
            }
            if options.reconnect_paragraphs
                && a.is_body()
                && b.is_body()
                && paragraph_boundary(a.first(), b.first()).is_some()
                && text::can_join(&a.text, &b.text)
            {
                let p = models
                    .paragraph
                    .probability(&features::paragraph(blocks, i, j));
                let threshold = if a.first().page == b.first().page {
                    0.35
                } else {
                    0.5
                };
                record_score(
                    &mut paragraph,
                    &mut decisions,
                    "paragraph",
                    a,
                    b,
                    p,
                    threshold,
                );
            }
            if options.group_graphics {
                if let Some(input) = features::graphic(blocks, i, j, pages, first_page) {
                    let p = models.graphic.probability(&input);
                    record_score(&mut graphic, &mut decisions, "graphic", a, b, p, 0.5);
                }
            }
        }
    }
    (table, paragraph, graphic, decisions)
}

impl DocumentBlock {
    fn from_region(page: usize, w: u32, h: u32, r: RecognizedRegion) -> Self {
        let region = r.prepared.region;
        let bbox = region.bbox;
        let normalized_bbox = [
            bbox[0] / w as f64,
            bbox[1] / h as f64,
            bbox[2] / w as f64,
            bbox[3] / h as f64,
        ]
        .map(|v| v.clamp(0., 1.));
        let crop = r.prepared.crop;
        let source = SourceRegion {
            page,
            id: region.id,
            label: region.label.clone(),
            bbox,
            normalized_bbox,
            crop: crop.clone(),
        };
        Self {
            label: region.label,
            route: r.prepared.route,
            text: r.text,
            crop,
            sources: vec![source],
            table: None,
            related: vec![],
            truncated: r.truncated,
            error: r.error,
        }
    }
    fn first(&self) -> &SourceRegion {
        &self.sources[0]
    }
    fn last(&self) -> &SourceRegion {
        self.sources.last().unwrap()
    }
    fn is_graphic(&self) -> bool {
        matches!(self.route, Route::Image | Route::Chart | Route::Table)
    }
    fn is_body(&self) -> bool {
        self.route == Route::Ocr
            && text::body_label(&self.label)
            && self.error.is_none()
            && !self.truncated
    }
    fn rendered_text(&self) -> String {
        self.table
            .as_ref()
            .map(Table::html)
            .unwrap_or_else(|| self.text.clone())
    }
    fn asset_markdown(&self, prefix: &str) -> String {
        self.crop
            .as_deref()
            .map(|p| format!("![{}]({prefix}{p})", self.label))
            .unwrap_or_default()
    }
    pub fn markdown(&self, asset_prefix: &str) -> String {
        let text = self.rendered_text();
        let mut sections = Vec::new();
        if let Some(error) = &self.error {
            if self.crop.is_some() {
                sections.push(self.asset_markdown(asset_prefix));
            }
            sections.push(format!("[Recognition error: {error}]"));
        } else {
            match self.route {
                Route::Image => sections.push(self.asset_markdown(asset_prefix)),
                Route::Chart => {
                    sections.push(self.asset_markdown(asset_prefix));
                    sections.push(if text.contains("|") || text.contains("<table") {
                        Table::parse(&text).map(|t| t.html()).unwrap_or(text)
                    } else {
                        text
                    });
                }
                Route::Ocr
                    if matches!(self.label.as_str(), "doc_title" | "paragraph_title")
                        && !text.starts_with('#')
                        && !text.trim().is_empty() =>
                {
                    sections.push(format!("## {text}"))
                }
                _ => sections.push(text),
            }
        }
        sections.extend(self.related.iter().map(|b| b.markdown(asset_prefix)));
        sections
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
    }
    fn viewer_blocks(&self, out: &mut Vec<Value>, group: Option<String>) {
        let group = if self.related.is_empty() {
            group
        } else {
            Some(format!("{}:{}", self.first().page, self.first().id))
        };
        out.push(json!({"id":self.first().id,"label":self.label,"route":self.route,"text":self.rendered_text(),
            "crop":self.crop,"truncated":self.truncated,"error":self.error,"source_regions":self.sources,"group_id":group}));
        for child in &self.related {
            child.viewer_blocks(out, group.clone());
        }
    }
}

impl ReconstructedPage {
    pub fn markdown(&self, prefix: &str) -> String {
        self.blocks
            .iter()
            .map(|b| b.markdown(prefix))
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
    }
    pub fn viewer_blocks(&self) -> Vec<Value> {
        let mut out = Vec::new();
        for b in &self.blocks {
            b.viewer_blocks(&mut out, None)
        }
        out
    }
}
impl ReconstructedDocument {
    pub fn markdown(&self, prefix: &str) -> String {
        self.pages
            .iter()
            .map(|p| p.markdown(prefix))
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
    }
    pub fn event_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for e in &self.events {
            *counts.entry(e.kind.clone()).or_default() += 1;
        }
        counts
    }
}

pub struct DocumentPostProcessor {
    pub options: PostprocessOptions,
    classifiers: Option<ReconstructionClassifiers>,
}
impl Default for DocumentPostProcessor {
    fn default() -> Self {
        Self {
            options: PostprocessOptions::default(),
            classifiers: None,
        }
    }
}
impl DocumentPostProcessor {
    pub fn with_classifiers(root: &Path) -> Result<Self> {
        Ok(Self {
            options: PostprocessOptions::default(),
            classifiers: Some(ReconstructionClassifiers::load(root)?),
        })
    }
    /// Supply one PDF's pages in order. The crop reader is used only for a
    /// conservative blank-image check; an unreadable asset is retained.
    pub fn reconstruct(
        &self,
        pages: Vec<PageInput>,
        mut read_crop: impl FnMut(&str) -> Result<RgbImage>,
    ) -> Result<ReconstructedDocument> {
        ensure!(
            pages.windows(2).all(|w| w[0].page < w[1].page),
            "Pages must be ordered and unique within one document"
        );
        let mut events = Vec::new();
        let mut flat = Vec::new();
        let page_numbers: Vec<_> = pages.iter().map(|p| p.page).collect();
        for page in pages {
            ensure!(page.width > 0 && page.height > 0, "Invalid page dimensions");
            let mut blocks: Vec<_> = page
                .regions
                .into_iter()
                .filter(|r| r.prepared.route != Route::Skip)
                .map(|r| DocumentBlock::from_region(page.page, page.width, page.height, r))
                .collect();
            for block in &mut blocks {
                if block.route == Route::Table && self.options.merge_tables && block.error.is_none()
                {
                    if let Some(table) = Table::parse(&block.text) {
                        if table.padded_cells > 0 {
                            event(
                                &mut events,
                                "table_structure_repaired",
                                format!(
                                    "Completed {} missing grid cell(s) with empty cells",
                                    table.padded_cells
                                ),
                                block.sources.clone(),
                            );
                        }
                        block.table = Some(table);
                    }
                }
                if self.options.repair_formatting && block.error.is_none() {
                    let (formatted, count) =
                        text::format_text(&block.text, block.route, &block.label);
                    if count > 0 {
                        event(
                            &mut events,
                            "formatting_repaired",
                            format!("{} delimiter/option/format repair(s)", count),
                            block.sources.clone(),
                        );
                    }
                    block.text = formatted;
                }
            }
            // Drop confirmed redundant OCR inside a table or text block, and
            // separately detected math already present in the enclosing text.
            if self.options.repair_formatting || self.options.merge_tables {
                blocks = deduplicate(blocks, &mut events);
            }
            if self.options.remove_decorative_noise {
                blocks.retain(|b| {
                    if definitely_blank(b, &mut read_crop) {
                        event(
                            &mut events,
                            "decorative_noise_removed",
                            "Blank or empty narrow peripheral crop".into(),
                            b.sources.clone(),
                        );
                        false
                    } else {
                        true
                    }
                });
            }
            flat.extend(blocks);
        }
        let scores = self.classifiers.as_ref().map(|models| {
            model_scores(
                &flat,
                models,
                self.options,
                page_numbers.len(),
                page_numbers.first().copied().unwrap_or(0),
            )
        });
        if self.options.merge_tables {
            flat = merge_tables(flat, &mut events, scores.as_ref().map(|s| &s.0));
        }
        if self.options.reconnect_paragraphs {
            flat = join_paragraphs(flat, &mut events, scores.as_ref().map(|s| &s.1));
        }
        if self.options.group_graphics {
            flat = if let Some(s) = &scores {
                group_graphics_learned(flat, &mut events, &s.2)
            } else {
                group_graphics(flat, &mut events)
            };
        }
        let mut by_page: BTreeMap<usize, Vec<DocumentBlock>> = BTreeMap::new();
        for block in flat {
            by_page.entry(block.first().page).or_default().push(block);
        }
        let pages = page_numbers
            .into_iter()
            .map(|page| ReconstructedPage {
                page,
                blocks: by_page.remove(&page).unwrap_or_default(),
            })
            .collect();
        Ok(ReconstructedDocument {
            pages,
            events,
            classifier_decisions: scores.map(|s| s.3).unwrap_or_default(),
        })
    }
}

fn event(
    out: &mut Vec<ReconstructionEvent>,
    kind: &str,
    detail: String,
    sources: Vec<SourceRegion>,
) {
    out.push(ReconstructionEvent {
        kind: kind.to_owned(),
        detail,
        sources,
    });
}
fn intersects(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.)
}
fn area(a: [f64; 4]) -> f64 {
    (a[2] - a[0]).max(0.) * (a[3] - a[1]).max(0.)
}
fn coverage(a: [f64; 4], b: [f64; 4]) -> f64 {
    intersects(a, b) / area(a).max(1e-12)
}
fn duplicate_words(small: &str, large: &str) -> bool {
    let needle = table::canonical(small);
    let hay = table::canonical(large);
    if needle.chars().count() < 3 {
        return false;
    }
    if hay.contains(&needle) {
        return true;
    }
    let tokens = |s: &str| {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase)
            .collect::<Vec<_>>()
    };
    let small = tokens(small);
    if small.len() < 4 {
        return false;
    }
    let large: HashSet<_> = tokens(large).into_iter().collect();
    small.iter().all(|token| large.contains(token))
}
fn running_content(label: &str) -> bool {
    matches!(
        label,
        "header" | "header_image" | "footer" | "footer_image" | "number"
    )
}

fn deduplicate(
    blocks: Vec<DocumentBlock>,
    events: &mut Vec<ReconstructionEvent>,
) -> Vec<DocumentBlock> {
    let mut removed = vec![false; blocks.len()];
    for (i, a) in blocks.iter().enumerate() {
        if running_content(&a.label) || a.error.is_some() || a.text.trim().is_empty() {
            continue;
        }
        let box_a = a.first().normalized_bbox;
        for (j, b) in blocks.iter().enumerate() {
            if i == j || b.error.is_some() || b.truncated {
                continue;
            }
            let box_b = b.first().normalized_bbox;
            if coverage(box_a, box_b) < 0.80 {
                continue;
            }
            let duplicate = if a.label == "inline_formula" && b.route == Route::Ocr {
                text::contains_recognized_formula(&b.text, &a.text)
            } else if a.route == Route::Ocr {
                if let Some(table) = &b.table {
                    duplicate_words(&a.text, &table.text())
                } else if b.route == Route::Ocr
                    && text::body_label(&a.label)
                    && text::body_label(&b.label)
                {
                    let aa = table::canonical(&a.text);
                    let bb = table::canonical(&b.text);
                    // Strict containment, and a tie-breaker for equal boxes.
                    (area(box_b) > area(box_a) * 1.10
                        || (aa == bb && area(box_b) >= area(box_a) && j < i))
                        && aa.chars().count() >= 4
                        && bb.contains(&aa)
                } else {
                    false
                }
            } else {
                false
            };
            if duplicate {
                let mut sources = a.sources.clone();
                sources.extend(b.sources.clone());
                event(
                    events,
                    "duplicate_region_removed",
                    "Recognized content already present in enclosing block".into(),
                    sources,
                );
                removed[i] = true;
                break;
            }
        }
    }
    blocks
        .into_iter()
        .zip(removed)
        .filter_map(|(b, remove)| (!remove).then_some(b))
        .collect()
}

fn definitely_blank(
    block: &DocumentBlock,
    read_crop: &mut impl FnMut(&str) -> Result<RgbImage>,
) -> bool {
    if running_content(&block.label) || block.error.is_some() {
        return false;
    }
    let b = block.first().normalized_bbox;
    if block.label == "aside_text" && block.text.trim().is_empty() {
        let raw = block.first().bbox;
        let w = (raw[2] - raw[0]).max(1.);
        let h = (raw[3] - raw[1]).max(1.);
        if (h / w > 12. && (b[0] < 0.10 || b[2] > 0.90))
            || (w / h > 12. && (b[1] < 0.10 || b[3] > 0.90))
        {
            return true;
        }
    }
    if block.route != Route::Image || !block.text.trim().is_empty() {
        return false;
    }
    let Some(crop) = &block.crop else {
        return false;
    };
    let Ok(image) = read_crop(crop) else {
        return false;
    };
    let sampled = image::imageops::thumbnail(&image, 96, 96);
    if sampled.is_empty() {
        return false;
    }
    let mut low = 255u8;
    let mut high = 0u8;
    for p in sampled.pixels() {
        for &v in &p.0 {
            low = low.min(v);
            high = high.max(v);
        }
    }
    low >= 200 && high.saturating_sub(low) < 8
}

fn table_geometry(a: &SourceRegion, b: &SourceRegion) -> (bool, bool) {
    if a.page.checked_add(1) != Some(b.page) {
        return (false, false);
    }
    let x = a.normalized_bbox;
    let y = b.normalized_bbox;
    let w1 = x[2] - x[0];
    let w2 = y[2] - y[0];
    let width = w1.min(w2) / w1.max(w2).max(1e-9);
    let aligned = width >= 0.72 && (x[0] - y[0]).abs() < 0.13;
    let boundary = x[3] >= 0.60 && y[1] <= 0.40;
    (
        aligned && boundary,
        aligned && width >= 0.90 && (x[0] - y[0]).abs() < 0.05 && x[3] >= 0.79 && y[1] <= 0.25,
    )
}
fn continuation_marker(text: &str) -> bool {
    let lower = text.to_lowercase();
    lower.contains("continued")
        || lower.contains("(cont.")
        || lower.contains("continuation")
        || lower.contains("تابع")
        || lower.contains("续表")
}
fn merge_tables(
    blocks: Vec<DocumentBlock>,
    events: &mut Vec<ReconstructionEvent>,
    scores: Option<&Scores>,
) -> Vec<DocumentBlock> {
    let mut out: Vec<DocumentBlock> = Vec::new();
    for mut current in blocks {
        if current.table.is_none() || current.error.is_some() || current.truncated {
            out.push(current);
            continue;
        }
        let candidate = out
            .iter()
            .rposition(|block| !running_content(&block.label))
            .and_then(|i| {
                if out[i].table.is_some() {
                    Some((i, None))
                } else if out[i].label == "figure_title"
                    && continuation_marker(&out[i].text)
                    && out[i].first().page == current.first().page
                {
                    out[..i]
                        .iter()
                        .rposition(|block| !running_content(&block.label))
                        .filter(|&previous| out[previous].table.is_some())
                        .map(|previous| (previous, Some(i)))
                } else {
                    None
                }
            });
        let Some((i, caption)) = candidate else {
            out.push(current);
            continue;
        };
        let previous = &out[i];
        let (compatible, strong) = table_geometry(previous.last(), current.first());
        let explicit = caption.is_some() || continuation_marker(&current.text);
        let evidence = if compatible && !previous.truncated && previous.error.is_none() {
            previous.table.as_ref().unwrap().continuation(
                current.table.as_ref().unwrap(),
                explicit,
                strong,
            )
        } else {
            None
        };
        let probability =
            scores.and_then(|s| s.get(&pair_key(previous.last(), current.first())).copied());
        let evidence = if scores.is_some() {
            let a = previous.table.as_ref().unwrap();
            let b = current.table.as_ref().unwrap();
            if compatible
                && !previous.truncated
                && previous.error.is_none()
                && a.columns == b.columns
                && a.columns >= 2
                && probability.is_some_and(|p| p >= 0.5)
            {
                Some(table::MergeEvidence {
                    repeated_headers: a.repeated_headers(b),
                    reason: "Paddle trained table continuation classifier",
                })
            } else {
                None
            }
        } else {
            evidence
        };
        let Some(evidence) = evidence else {
            out.push(current);
            continue;
        };
        let mut sources = previous.sources.clone();
        sources.extend(current.sources.clone());
        if let Some(caption_index) = caption {
            let continued = out.remove(caption_index);
            out[i].related.push(continued);
        }
        let previous = &mut out[i];
        let split_row = previous
            .table
            .as_mut()
            .unwrap()
            .append(current.table.as_ref().unwrap(), evidence.repeated_headers);
        previous.sources.append(&mut current.sources);
        previous.related.append(&mut current.related);
        event(
            events,
            "tables_merged",
            format!(
                "{}; {} repeated row(s) omitted{}",
                evidence.reason,
                evidence.repeated_headers,
                if split_row {
                    "; complementary split row repaired"
                } else {
                    ""
                }
            ),
            sources,
        );
    }
    out
}
fn paragraph_boundary(a: &SourceRegion, b: &SourceRegion) -> Option<&'static str> {
    let x = a.normalized_bbox;
    let y = b.normalized_bbox;
    if a.page.checked_add(1) == Some(b.page) && x[3] >= 0.60 && y[1] <= 0.40 {
        let previous_width = x[2] - x[0];
        let next_width = y[2] - y[0];
        let width_similarity =
            previous_width.min(next_width) / previous_width.max(next_width).max(1e-9);
        // An incorrectly labelled running footer can look like an unfinished
        // sentence. Require a compatible text column before joining pages.
        if width_similarity >= 0.55 && (x[0] - y[0]).abs() <= 0.22 {
            return Some("paragraph_joined_across_pages");
        }
    }
    if a.page == b.page {
        let separated = x[2] <= y[0] + 0.025 || y[2] <= x[0] + 0.025;
        let reset = x[3] - y[1] >= 0.18;
        if separated && reset {
            return Some("paragraph_joined_across_columns");
        }
    }
    None
}
fn join_paragraphs(
    blocks: Vec<DocumentBlock>,
    events: &mut Vec<ReconstructionEvent>,
    scores: Option<&Scores>,
) -> Vec<DocumentBlock> {
    let mut out: Vec<DocumentBlock> = Vec::new();
    for mut current in blocks {
        let candidate = if current.is_body() {
            let choices = out
                .iter()
                .enumerate()
                .rev()
                .take(if scores.is_some() { 8 } else { 1 })
                .filter_map(|(i, previous)| {
                    if !previous.is_body() || !text::can_join(&previous.text, &current.text) {
                        return None;
                    }
                    let kind = paragraph_boundary(previous.last(), current.first())?;
                    let threshold = if previous.last().page == current.first().page {
                        0.35
                    } else {
                        0.5
                    };
                    let probability = if let Some(scores) = scores {
                        let p = *scores.get(&pair_key(previous.last(), current.first()))?;
                        if p < threshold {
                            return None;
                        }
                        // Ignore a narrow running footer or a nested formula when
                        // locating the prior paragraph. Their content stays in
                        // the document even if it was separately recognized.
                        let permitted = out[i + 1..].iter().all(|intermediate| {
                            let s = intermediate.first();
                            let b = s.normalized_bbox;
                            let prev = previous.last();
                            if running_content(&intermediate.label)
                                && (s.page == prev.page || s.page == current.first().page)
                            {
                                return true;
                            }
                            s.page == prev.page
                                && (intermediate.label == "inline_formula"
                                    && coverage(b, prev.normalized_bbox) >= 0.75
                                    || prev.page != current.first().page
                                        && b[1] >= 0.95
                                        && b[3] - b[1] <= 0.035
                                        && b[2] - b[0] <= 0.45)
                        });
                        if !permitted {
                            return None;
                        }
                        p
                    } else {
                        1.
                    };
                    Some((i, kind, probability))
                });
            choices.max_by(|a, b| a.2.total_cmp(&b.2))
        } else {
            None
        };
        if let Some((i, kind, _)) = candidate {
            let previous = &mut out[i];
            let mut sources = previous.sources.clone();
            sources.extend(current.sources.clone());
            previous.text = text::join(&previous.text, &current.text);
            previous.sources.append(&mut current.sources);
            event(
                events,
                kind,
                if scores.is_some() {
                    "Paddle trained paragraph gate accepted the boundary".into()
                } else {
                    "Geometric boundary plus a linguistic continuation; enumeration and heading boundaries preserved".into()
                },
                sources,
            );
        } else {
            out.push(current);
        }
    }
    out
}

fn graphic_score(text: &DocumentBlock, visual: &DocumentBlock) -> Option<f64> {
    if running_content(&text.label) || running_content(&visual.label) {
        return None;
    }
    // Group image fragments inside a larger graphic while retaining every
    // actual crop. Strictly increasing parent area prevents cycles.
    if text.route == Route::Image
        && matches!(visual.route, Route::Image | Route::Chart)
        && text.first().page == visual.first().page
    {
        let x = text.first().normalized_bbox;
        let y = visual.first().normalized_bbox;
        if area(y) > area(x) * 1.15 && coverage(x, y) >= 0.75 {
            return Some(2.0 + coverage(x, y));
        }
    }
    if text.route != Route::Ocr
        || !visual.is_graphic()
        || text.error.is_some()
        || text.text.trim().is_empty()
    {
        return None;
    }
    let a = text.first();
    let b = visual.first();
    if a.page != b.page {
        return None;
    }
    let x = a.normalized_bbox;
    let y = b.normalized_bbox;
    // OCR inside a picture/chart is related visual text, not body text.
    if matches!(visual.route, Route::Image | Route::Chart)
        && coverage(x, y) >= 0.85
        && matches!(
            text.label.as_str(),
            "text" | "figure_title" | "vision_footnote" | "aside_text"
        )
    {
        return Some(2.0 + coverage(x, y));
    }
    if !matches!(text.label.as_str(), "figure_title" | "vision_footnote") {
        return None;
    }
    let horizontal = (x[2].min(y[2]) - x[0].max(y[0])).max(0.0);
    let overlap = horizontal / (x[2] - x[0]).min(y[2] - y[0]).max(1e-9);
    let gap = (x[1].max(y[1]) - x[3].min(y[3])).max(0.);
    let center = ((x[0] + x[2] - y[0] - y[2]) * 0.5).abs();
    (overlap >= 0.40 && gap <= 0.075).then_some(overlap - gap * 5. - center)
}
fn group_graphics(
    blocks: Vec<DocumentBlock>,
    events: &mut Vec<ReconstructionEvent>,
) -> Vec<DocumentBlock> {
    let mut assignments = vec![None; blocks.len()];
    for (i, t) in blocks.iter().enumerate() {
        let target = blocks
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .filter_map(|(j, g)| graphic_score(t, g).map(|score| (j, score)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((j, _)) = target {
            assignments[i] = Some(j);
        }
    }
    let mut slots: Vec<_> = blocks.into_iter().map(Some).collect();
    for (i, maybe_parent) in assignments.iter().enumerate() {
        if let Some(mut j) = *maybe_parent {
            while let Some(parent) = assignments[j] {
                j = parent;
            }
            let Some(child) = slots[i].take() else {
                continue;
            };
            if let Some(parent) = slots[j].as_mut() {
                let mut sources = parent.sources.clone();
                sources.extend(child.sources.clone());
                event(
                    events,
                    "graphic_text_grouped",
                    "Associated caption or text inside visual component".into(),
                    sources,
                );
                parent.related.push(child);
            } else {
                slots[i] = Some(child);
            }
        }
    }
    slots.into_iter().flatten().collect()
}

/// Apply Paddle's probability-ranked component grouping, preserving each crop
/// and every associated text block. Table captions use Iron's geometric rule.
fn group_graphics_learned(
    blocks: Vec<DocumentBlock>,
    events: &mut Vec<ReconstructionEvent>,
    scores: &Scores,
) -> Vec<DocumentBlock> {
    let mut edges = Vec::new();
    for (i, a) in blocks.iter().enumerate() {
        for (j, b) in blocks.iter().enumerate().skip(i + 1) {
            if b.first().page != a.first().page {
                break;
            }
            if running_content(&a.label) || running_content(&b.label) {
                continue;
            }
            if let Some(&p) = scores.get(&pair_key(a.first(), b.first())) {
                if p >= 0.5 {
                    edges.push((i, j, p));
                }
            }
            if (a.route == Route::Table && graphic_score(b, a).is_some())
                || (b.route == Route::Table && graphic_score(a, b).is_some())
            {
                edges.push((i, j, 1.));
            }
        }
    }
    edges.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    let mut owners: Vec<_> = (0..blocks.len()).collect();
    let mut groups: Vec<Vec<usize>> = (0..blocks.len()).map(|i| vec![i]).collect();
    let mut boxes: Vec<_> = blocks.iter().map(|b| b.first().normalized_bbox).collect();
    for (i, j, _) in edges {
        let (a, b) = (owners[i], owners[j]);
        if a == b {
            continue;
        }
        let (x, y) = (boxes[a], boxes[b]);
        let u = [
            x[0].min(y[0]),
            x[1].min(y[1]),
            x[2].max(y[2]),
            x[3].max(y[3]),
        ];
        let sum: f64 = groups[a]
            .iter()
            .chain(&groups[b])
            .map(|&k| area(blocks[k].first().normalized_bbox))
            .sum();
        if groups[a].len() + groups[b].len() > 6 || area(u) > 0.55 || sum < 0.25 * area(u) {
            continue;
        }
        let other = std::mem::take(&mut groups[b]);
        for &k in &other {
            owners[k] = a;
        }
        groups[a].extend(other);
        boxes[a] = u;
    }
    let mut slots: Vec<_> = blocks.into_iter().map(Some).collect();
    for mut inds in groups.into_iter().filter(|v| v.len() > 1) {
        inds.sort_unstable();
        let parent = inds
            .iter()
            .copied()
            .filter(|&i| slots[i].as_ref().unwrap().is_graphic())
            .max_by(|&i, &j| {
                area(slots[i].as_ref().unwrap().first().normalized_bbox)
                    .total_cmp(&area(slots[j].as_ref().unwrap().first().normalized_bbox))
            });
        let Some(parent) = parent else { continue };
        let mut block = slots[parent].take().unwrap();
        for i in inds.into_iter().filter(|&i| i != parent) {
            let child = slots[i].take().unwrap();
            let mut sources = block.sources.clone();
            sources.extend(child.sources.clone());
            event(
                events,
                "graphic_text_grouped",
                "Paddle-trained graphic grouping or table caption association".into(),
                sources,
            );
            block.related.push(child);
        }
        slots[parent] = Some(block);
    }
    slots.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{document_layout::Region, document_regions::PreparedRegion};
    use image::Rgb;

    fn r(id: usize, label: &str, route: Route, bbox: [f64; 4], text: &str) -> RecognizedRegion {
        let [x0, y0, x1, y1] = bbox;
        RecognizedRegion {
            prepared: PreparedRegion {
                region: Region {
                    id,
                    class_id: 0,
                    label: label.into(),
                    score: 1.,
                    query_id: id,
                    reading_order: id,
                    quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    bbox,
                    crop_box: bbox.map(|x| x as u32),
                },
                route,
                excluded_reason: None,
                prompt: route.prompt().map(str::to_owned),
                crop: Some(format!("{id}.jpg")),
                crop_width: (x1 - x0) as u32,
                crop_height: (y1 - y0) as u32,
            },
            text: text.into(),
            seconds: 0.,
            completion_tokens: None,
            truncated: false,
            error: None,
        }
    }
    fn page(page: usize, regions: Vec<RecognizedRegion>) -> PageInput {
        PageInput {
            page,
            width: 1000,
            height: 1000,
            regions,
        }
    }
    #[test]
    fn document_table_and_paragraph_continue_across_pages() {
        let a = page(
            1,
            vec![r(
                1,
                "table",
                Route::Table,
                [100., 500., 900., 970.],
                "<fcel>Item<fcel>Qty<fcel>Cost<nl><fcel>A<fcel>2<fcel>10<nl><fcel>B<ecel><fcel>20<nl>",
            )],
        );
        let b = page(
            2,
            vec![
                r(
                    2,
                    "table",
                    Route::Table,
                    [100., 30., 900., 400.],
                    "<fcel>Item<fcel>Qty<fcel>Cost<nl><fcel>B<fcel>4<ecel><nl><fcel>C<fcel>3<fcel>30<nl>",
                ),
                r(
                    3,
                    "text",
                    Route::Ocr,
                    [100., 800., 900., 950.],
                    "The analysis of this image continues on the",
                ),
            ],
        );
        let c = page(
            3,
            vec![r(
                4,
                "text",
                Route::Ocr,
                [100., 20., 900., 100.],
                "next page with more detail.",
            )],
        );
        let d = DocumentPostProcessor::default()
            .reconstruct(vec![a, b, c], |_| Ok(RgbImage::new(1, 1)))
            .unwrap();
        let table = d.pages[0].blocks[0].table.as_ref().unwrap();
        assert_eq!(table.rows, 4);
        assert!(table.html().contains(">4</td>"));
        assert_eq!(table.html().matches(">Item<").count(), 1);
        let paragraph = &d.pages[1].blocks[0];
        assert!(paragraph.text.ends_with("the next page with more detail."));
        assert_eq!(paragraph.sources.len(), 2);
        assert!(d.pages[2].blocks.is_empty());
        assert_eq!(d.event_counts()["tables_merged"], 1);
        assert_eq!(d.event_counts()["paragraph_joined_across_pages"], 1);
    }

    #[test]
    fn narrow_misclassified_footer_does_not_join_body() {
        let a = page(
            1,
            vec![r(
                1,
                "text",
                Route::Ocr,
                [38., 977., 335., 993.],
                "Final Examination CSI367 Fall 2016",
            )],
        );
        let b = page(
            2,
            vec![r(
                2,
                "text",
                Route::Ocr,
                [49., 3., 986., 52.],
                "filter, prove the following equation.",
            )],
        );
        let doc = DocumentPostProcessor::default()
            .reconstruct(vec![a, b], |_| Ok(RgbImage::new(1, 1)))
            .unwrap();
        assert_eq!(doc.pages[0].blocks.len(), 1);
        assert_eq!(doc.pages[1].blocks.len(), 1);
        assert!(
            !doc.event_counts()
                .contains_key("paragraph_joined_across_pages")
        );
    }

    #[test]
    fn grouping_noise_columns_and_inline_formula() {
        let p = page(
            1,
            vec![
                r(
                    1,
                    "text",
                    Route::Ocr,
                    [20., 600., 450., 930.],
                    "This explanation continues into the",
                ),
                r(
                    2,
                    "text",
                    Route::Ocr,
                    [530., 20., 980., 200.],
                    "adjacent column with further evidence.",
                ),
                r(3, "image", Route::Image, [550., 300., 900., 600.], ""),
                r(
                    4,
                    "figure_title",
                    Route::Ocr,
                    [560., 610., 900., 640.],
                    "Figure 1. Example",
                ),
                r(5, "image", Route::Image, [10., 10., 20., 20.], ""),
                r(
                    6,
                    "text",
                    Route::Ocr,
                    [500., 700., 950., 760.],
                    r"Find \(D_4(p,q)\)",
                ),
                r(
                    7,
                    "inline_formula",
                    Route::Formula,
                    [600., 720., 720., 750.],
                    r"\[\mathrm{D}_{4}(p,q)\]",
                ),
            ],
        );
        let d = DocumentPostProcessor::default()
            .reconstruct(vec![p], |path| {
                Ok(RgbImage::from_pixel(
                    16,
                    16,
                    if path == "5.jpg" {
                        Rgb([255; 3])
                    } else {
                        Rgb([0; 3])
                    },
                ))
            })
            .unwrap();
        let counts = d.event_counts();
        assert_eq!(counts["paragraph_joined_across_columns"], 1);
        assert_eq!(counts["graphic_text_grouped"], 1);
        assert_eq!(counts["decorative_noise_removed"], 1);
        assert_eq!(counts["duplicate_region_removed"], 1);
        assert!(d.markdown("").contains("Figure 1. Example"));
        assert!(d.markdown("").contains("Find $D_4(p,q)$"));
        assert!(!d.markdown("").contains("5.jpg"));
    }
}
