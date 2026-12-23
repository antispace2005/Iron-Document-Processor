//! Native OCRia-nano text-line engine (vendored from LiteParse).
use serde::{Deserialize, Serialize};
#[allow(unexpected_cfgs)]
pub mod ocria;

/// One OCR detection, a word or a line, with its box and confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub text: String,
    /// Bounding box in pixel coordinates: [x1, y1, x2, y2] (left, top, right, bottom).
    pub bbox: [f32; 4],
    /// Confidence score in 0.0–1.0 range.
    pub confidence: f32,
    /// Optional 4-point polygon of the (possibly rotated) detection,
    /// ordered top-left → top-right → bottom-right → bottom-left in the
    /// glyphs' upright reading frame. When present, allows the projector
    /// to recover orientation for rotated text. None for axis-aligned-only
    /// engines (e.g. Tesseract word boxes).
    pub polygon: Option<[[f32; 2]; 4]>,
    /// Measured word boxes in reading order, in the result's pixel space.
    /// Used when their count equals the cleaned text's whitespace-separated words.
    /// Output word text comes from that text. Otherwise the result keeps one box.
    #[serde(default)]
    pub words: Vec<OcrWord>,
    /// The line's rotation as the engine measured it, in degrees
    /// counter-clockwise in [0, 360). None when the engine sent no angle;
    /// merging then infers it from the polygon's point order.
    #[serde(default)]
    pub rotation: Option<f32>,
    /// A short token read from a region the detector scored under its threshold (ocria-nano's
    /// faint pass). The table model reads it as an opaque token: see `table_model::ocr_units`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub faint: bool,
}

/// One word an OCR engine measured inside a line-level result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    /// Axis-aligned box in pixel coordinates: [x1, y1, x2, y2].
    pub bbox: [f32; 4],
}
