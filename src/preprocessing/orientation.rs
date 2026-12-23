//! PP-LCNet document orientation using the selected ONNX backend.
use crate::backend::{AdaptiveSession, DevicePreference};
use anyhow::{Result, bail};
use image::{RgbImage, imageops};
use ort::value::Tensor;
use serde_json::{Value, json};
use std::path::Path;

pub struct OrientationCorrector {
    session: AdaptiveSession,
}

impl OrientationCorrector {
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

    /// Compute the center crop directly with the same half-pixel bilinear convention.
    fn tensor(image: &RgbImage) -> Vec<f32> {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let ratio = 256.0 / w.min(h) as f64;
        let (rw, rh) = (
            (w as f64 * ratio).round_ties_even() as usize,
            (h as f64 * ratio).round_ties_even() as usize,
        );
        let (left, top) = ((rw - 224) / 2, (rh - 224) / 2);
        let means = [0.485_f32, 0.456, 0.406];
        let std = [0.229_f32, 0.224, 0.225];
        let raw = image.as_raw();
        let mut result = vec![0.0; 3 * 224 * 224];
        for y in 0..224 {
            let sy =
                (((y + top) as f64 + 0.5) * h as f64 / rh as f64 - 0.5).clamp(0.0, (h - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = sy - y0 as f64;
            for x in 0..224 {
                let sx = (((x + left) as f64 + 0.5) * w as f64 / rw as f64 - 0.5)
                    .clamp(0.0, (w - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let fx = sx - x0 as f64;
                for c in 0..3 {
                    let a = raw[(y0 * w + x0) * 3 + c] as f64;
                    let b = raw[(y0 * w + x1) * 3 + c] as f64;
                    let d = raw[(y1 * w + x0) * 3 + c] as f64;
                    let e = raw[(y1 * w + x1) * 3 + c] as f64;
                    let px = ((a * (1.0 - fx) + b * fx) * (1.0 - fy)
                        + (d * (1.0 - fx) + e * fx) * fy)
                        .round() as f32;
                    result[c * 224 * 224 + y * 224 + x] = (px / 255.0 - means[c]) / std[c];
                }
            }
        }
        result
    }

    pub fn correct(&mut self, image: RgbImage) -> Result<(RgbImage, Value)> {
        let input = Self::tensor(&image);
        let scores = self.session.run(|session| {
            let tensor = Tensor::from_array(([1usize, 3, 224, 224], input.clone()))?;
            let outputs = session.run(ort::inputs![tensor])?;
            let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;
            if scores.len() != 4 || scores.iter().any(|s| !s.is_finite()) {
                bail!("PP-LCNet returned invalid orientation scores");
            }
            Ok(scores.to_vec())
        })?;
        let class = (0..4)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        let corrected = match class {
            0 => image,
            1 => imageops::rotate270(&image),
            2 => imageops::rotate180(&image),
            _ => imageops::rotate90(&image),
        };
        Ok((
            corrected,
            json!({
                "rotation_ccw_degrees": class * 90, "confidence": scores[class],
                "class_scores": {"0": scores[0], "90": scores[1], "180": scores[2], "270": scores[3]},
                "changed": class != 0, "backend":self.session.backend(), "backend_selection":self.session.reason()
            }),
        ))
    }
}
