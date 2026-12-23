//! PP-DocLayoutV4: quadrilateral detection, reading order, and page geometry.
mod reading_order;
use crate::backend::{AdaptiveSession, DevicePreference};
use anyhow::{Result, ensure};
use image::RgbImage;
use ort::value::Tensor;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

const SIDE: usize = 800;
pub const LABELS: [&str; 25] = [
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LayoutOptions {
    pub confidence_threshold: f32,
    pub non_max_suppression: bool,
    pub suppress_contained: bool,
}
impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.30,
            non_max_suppression: true,
            suppress_contained: true,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Region {
    pub id: usize,
    pub class_id: usize,
    pub label: String,
    pub score: f32,
    pub query_id: usize,
    pub reading_order: usize,
    pub quad: [[f64; 2]; 4],
    pub bbox: [f64; 4],
    /// Integer rectangle clipped to the page, suitable for the recognition crop.
    pub crop_box: [u32; 4],
}
struct RawOutput {
    rows: Vec<f32>,
    query_ids: Vec<i64>,
    relative: Vec<f32>,
    successor: Vec<f32>,
    warp: Vec<f32>,
    count: usize,
    queries: usize,
}

#[derive(Debug, Serialize)]
pub struct LayoutResult {
    pub regions: Vec<Region>,
    pub warp_params: Vec<f32>,
    pub raw_candidates: usize,
    pub threshold_candidates: usize,
    pub inference_seconds: f64,
    pub backend: String,
    pub backend_selection: String,
}
impl LayoutResult {
    pub fn metadata(&self, options: LayoutOptions) -> Value {
        let mut counts = std::collections::BTreeMap::new();
        for region in &self.regions {
            *counts.entry(region.label.as_str()).or_insert(0usize) += 1;
        }
        json!({"changed":false,"region_count":self.regions.len(),"raw_candidates":self.raw_candidates,
            "threshold_candidates":self.threshold_candidates,"confidence_threshold":options.confidence_threshold,
            "non_max_suppression":options.non_max_suppression,"suppress_contained":options.suppress_contained,
            "class_counts":counts,"regions":self.regions,"warp_params":self.warp_params,
            "inference_seconds":self.inference_seconds,"backend":self.backend,"backend_selection":self.backend_selection,
            "coordinate_space":"preprocessed page pixels (unmodified image)"})
    }
}

fn cubic_weights(t: f64) -> [f32; 4] {
    let a = -0.75;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (a * (t3 - 2. * t2 + t)) as f32,
        ((a + 2.) * t3 - (a + 3.) * t2 + 1.) as f32,
        (-(a + 2.) * t3 + (2. * a + 3.) * t2 - a * t) as f32,
        (a * (-t3 + t2)) as f32,
    ]
}
fn axis_samples(length: usize) -> Vec<([usize; 4], [f32; 4])> {
    (0..SIDE)
        .map(|i| {
            let position = (i as f64 + 0.5) * length as f64 / SIDE as f64 - 0.5;
            let start = position.floor() as isize;
            let ids = std::array::from_fn(|j| {
                (start + j as isize - 1).clamp(0, length as isize - 1) as usize
            });
            (ids, cubic_weights(position - position.floor()))
        })
        .collect()
}
fn model_input(image: &RgbImage) -> Vec<f32> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let xs = axis_samples(w);
    let ys = axis_samples(h);
    let raw = image.as_raw();
    // Bicubic separable resize with OpenCV's cubic coefficient (-0.75).
    let mut intermediate = vec![0f32; h * SIDE * 3];
    intermediate
        .par_chunks_mut(SIDE * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, (indices, weights)) in xs.iter().enumerate() {
                for c in 0..3 {
                    row[x * 3 + c] = (0..4)
                        .map(|i| raw[(y * w + indices[i]) * 3 + c] as f32 * weights[i])
                        .sum();
                }
            }
        });
    let mut tensor = vec![0f32; 3 * SIDE * SIDE];
    tensor
        .par_chunks_mut(SIDE)
        .enumerate()
        .for_each(|(plane_row, row)| {
            let c = plane_row / SIDE;
            let y = plane_row % SIDE;
            let (indices, weights) = ys[y];
            for x in 0..SIDE {
                let v: f32 = (0..4)
                    .map(|i| intermediate[(indices[i] * SIDE + x) * 3 + c] * weights[i])
                    .sum();
                row[x] = v.round_ties_even().clamp(0., 255.) / 255.;
            }
        });
    tensor
}
fn signed_area(points: &[[f64; 2]]) -> f64 {
    if points.len() < 3 {
        return 0.;
    }
    (0..points.len())
        .map(|i| {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>()
        / 2.
}
fn cross(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}
pub(crate) fn intersection_area(a: &Region, b: &Region) -> f64 {
    if a.bbox[2] <= b.bbox[0]
        || b.bbox[2] <= a.bbox[0]
        || a.bbox[3] <= b.bbox[1]
        || b.bbox[3] <= a.bbox[1]
    {
        return 0.;
    }
    let mut subject = a.quad.to_vec();
    let sign = signed_area(&b.quad).signum();
    if sign == 0. {
        return 0.;
    }
    // Convex polygon clipping, suitable for the model's four-corner regions.
    for i in 0..4 {
        if subject.is_empty() {
            break;
        }
        let edge_a = b.quad[i];
        let edge_b = b.quad[(i + 1) % 4];
        let input = std::mem::take(&mut subject);
        let mut prev = *input.last().unwrap();
        let mut prev_distance = sign * cross(edge_a, edge_b, prev);
        for current in input {
            let distance = sign * cross(edge_a, edge_b, current);
            if (prev_distance >= 0.) != (distance >= 0.) {
                let t = prev_distance / (prev_distance - distance);
                subject.push([
                    prev[0] + t * (current[0] - prev[0]),
                    prev[1] + t * (current[1] - prev[1]),
                ]);
            }
            if distance >= 0. {
                subject.push(current);
            }
            prev = current;
            prev_distance = distance;
        }
    }
    signed_area(&subject).abs()
}
pub(crate) fn polygon_area(r: &Region) -> f64 {
    signed_area(&r.quad).abs()
}

fn postprocess(
    raw: &RawOutput,
    options: LayoutOptions,
    width: f64,
    height: f64,
) -> (Vec<Region>, usize) {
    let mut regions: Vec<_> = raw
        .rows
        .chunks_exact(10)
        .take(raw.count)
        .enumerate()
        .filter_map(|(i, row)| {
            let class_id = row[0] as usize;
            if !row.iter().all(|v| v.is_finite())
                || row[0] < 0.
                || class_id >= LABELS.len()
                || row[1] <= options.confidence_threshold
            {
                return None;
            }
            let query = raw.query_ids[i];
            if query < 0 || query as usize >= raw.queries {
                return None;
            }
            let quad: [[_; 2]; 4] =
                std::array::from_fn(|j| [row[2 + j * 2] as f64, row[3 + j * 2] as f64]);
            let bbox = [
                quad.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
                quad.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
                quad.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
                quad.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
            ];
            if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] || signed_area(&quad).abs() <= 0.0 {
                return None;
            }
            Some(Region {
                id: 0,
                class_id,
                label: LABELS[class_id].to_owned(),
                score: row[1],
                query_id: query as usize,
                reading_order: 0,
                quad,
                bbox,
                crop_box: [0; 4],
            })
        })
        .collect();
    let threshold_count = regions.len();
    let order = reading_order::decode(
        &regions.iter().map(|r| r.query_id).collect::<Vec<_>>(),
        &raw.relative,
        &raw.successor,
        raw.queries,
    );
    for (region, rank) in regions.iter_mut().zip(order) {
        region.reading_order = rank;
    }
    if options.non_max_suppression {
        regions.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept: Vec<Region> = Vec::new();
        for region in regions {
            let duplicate = kept.iter().any(|other| {
                let intersection = intersection_area(other, &region);
                let union = polygon_area(other) + polygon_area(&region) - intersection;
                let threshold = if region.class_id == other.class_id {
                    0.60
                } else {
                    0.98
                };
                union > 0. && intersection / union >= threshold
            });
            if !duplicate {
                kept.push(region);
            }
        }
        regions = kept;
    }
    // Match the reference's nearly-full-page image suppression.
    if regions.len() > 1 {
        let limit = width * height * if width > height { 0.82 } else { 0.93 };
        if regions
            .iter()
            .any(|r| r.label != "image" || polygon_area(r) <= limit)
        {
            regions.retain(|r| r.label != "image" || polygon_area(r) <= limit);
        }
    }
    // VL-1.8 uses "large" containment for chart, display/inline formulas and titles.
    if options.suppress_contained {
        let remove: Vec<bool> = regions
            .iter()
            .enumerate()
            .map(|(i, a)| {
                regions.iter().enumerate().any(|(j, b)| {
                    i != j
                        && matches!(b.class_id, 3 | 5 | 6 | 15 | 17)
                        && polygon_area(a) > 0.
                        && intersection_area(a, b) / polygon_area(a) >= 0.9
                })
            })
            .collect();
        regions = regions
            .into_iter()
            .zip(remove)
            .filter_map(|(r, drop)| (!drop).then_some(r))
            .collect();
    }
    regions.sort_by(|a, b| {
        a.reading_order
            .cmp(&b.reading_order)
            .then_with(|| b.score.total_cmp(&a.score))
    });
    for region in &mut regions {
        let [x1, y1, x2, y2] = region.bbox;
        region.crop_box = [
            x1.floor().clamp(0., width) as u32,
            y1.floor().clamp(0., height) as u32,
            x2.ceil().clamp(0., width) as u32,
            y2.ceil().clamp(0., height) as u32,
        ];
    }
    regions.retain(|r| r.crop_box[2] > r.crop_box[0] && r.crop_box[3] > r.crop_box[1]);
    for (i, region) in regions.iter_mut().enumerate() {
        region.id = i + 1;
    }
    (regions, threshold_count)
}

pub struct LayoutDetector {
    session: AdaptiveSession,
}
impl LayoutDetector {
    pub fn new(runtime: &Path, model: &Path, threads: usize) -> Result<Self> {
        Self::with_preference(runtime, model, threads, DevicePreference::Auto)
    }
    pub fn with_preference(
        runtime: &Path,
        model: &Path,
        threads: usize,
        preference: DevicePreference,
    ) -> Result<Self> {
        Ok(Self {
            session: AdaptiveSession::new(runtime, model, threads, preference)?,
        })
    }
    pub fn detect(&mut self, image: &RgbImage, options: LayoutOptions) -> Result<LayoutResult> {
        ensure!(
            (0.0..=1.0).contains(&options.confidence_threshold),
            "Invalid layout confidence threshold"
        );
        ensure!(image.width() > 0 && image.height() > 0, "Empty page");
        let input = model_input(image);
        let (w, h) = (image.width() as f32, image.height() as f32);
        let inference_start = Instant::now();
        let raw = self.session.run(|session| {
            let tensor = Tensor::from_array(([1usize, 3, SIDE, SIDE], input.clone()))?;
            let shape = Tensor::from_array(([1usize, 2], vec![SIDE as f32, SIDE as f32]))?;
            let scale = Tensor::from_array(([1usize, 2], vec![SIDE as f32 / h, SIDE as f32 / w]))?;
            let out = session
                .run(ort::inputs!["image"=>tensor,"im_shape"=>shape,"scale_factor"=>scale])?;
            ensure!(out.len() == 6, "Unexpected PP-DocLayoutV4 output count");
            let (rows_shape, rows) = out[0].try_extract_tensor::<f32>()?;
            let (_, count) = out[1].try_extract_tensor::<i32>()?;
            let (_, query) = out[2].try_extract_tensor::<i64>()?;
            let (rel_shape, relative) = out[3].try_extract_tensor::<f32>()?;
            let (succ_shape, successor) = out[4].try_extract_tensor::<f32>()?;
            let (_, warp) = out[5].try_extract_tensor::<f32>()?;
            ensure!(
                rows_shape.len() == 2
                    && rows_shape[1] == 10
                    && count.len() == 1
                    && count[0] >= 0
                    && rel_shape.len() == 3
                    && rel_shape[0] == 1
                    && rel_shape[1] == rel_shape[2]
                    && rel_shape == succ_shape
                    && warp.len() == 5,
                "Unexpected PP-DocLayoutV4 output dimensions"
            );
            let n = count[0] as usize;
            let queries = rel_shape[1] as usize;
            ensure!(
                n <= rows.len() / 10
                    && n <= query.len()
                    && relative.len() == queries * queries
                    && successor.len() == queries * queries
                    && warp.iter().all(|v| v.is_finite()),
                "Invalid PP-DocLayoutV4 output"
            );
            Ok(RawOutput {
                rows: rows.to_vec(),
                count: n,
                query_ids: query.to_vec(),
                relative: relative.to_vec(),
                successor: successor.to_vec(),
                warp: warp.to_vec(),
                queries,
            })
        })?;
        let seconds = inference_start.elapsed().as_secs_f64();
        let (regions, threshold_candidates) = postprocess(&raw, options, w as f64, h as f64);
        Ok(LayoutResult {
            regions,
            warp_params: raw.warp,
            raw_candidates: raw.count,
            threshold_candidates,
            inference_seconds: seconds,
            backend: self.session.backend().into(),
            backend_selection: self.session.reason().into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rect(x: f64, y: f64, w: f64, h: f64) -> Region {
        Region {
            id: 0,
            class_id: 22,
            label: "text".to_owned(),
            score: 0.9,
            query_id: 0,
            reading_order: 0,
            quad: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            bbox: [x, y, x + w, y + h],
            crop_box: [0; 4],
        }
    }
    #[test]
    fn quad_intersection() {
        assert_eq!(
            intersection_area(&rect(0., 0., 10., 10.), &rect(5., 5., 10., 10.)),
            25.
        );
    }
    #[test]
    fn constant_resize_preserves_color() {
        let image = RgbImage::from_pixel(13, 19, image::Rgb([120, 70, 220]));
        let input = model_input(&image);
        for (c, value) in [120., 70., 220.].into_iter().enumerate() {
            assert!(
                input[c * SIDE * SIDE..(c + 1) * SIDE * SIDE]
                    .iter()
                    .all(|x| (*x - value / 255.0).abs() < 1e-6)
            );
        }
    }
}
