//! Composable document recognition processors.
use crate::document_layout::{Region, intersection_area, polygon_area};
use crate::document_regions::{
    PreparedPage, PreparedRegion, RecognizedPage, RecognizedRegion, RegionOptions, Route,
    prepare_regions_with_options,
    recognition::{RecognitionResponse, Recognizer},
};
use crate::ocr::ocria::{OcriaEngine, OcriaOptions};
pub use crate::ocr::{OcrResult, OcrWord};
use crate::preprocessing::AdaptiveBorder;
use anyhow::{Context, Result};
use image::RgbImage;
use std::{path::Path, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRoute {
    NanoText,
    Paddle,
    Preserve,
    Skip,
}

/// Routes only layout-classified text to OCRia-nano. Specialized regions keep
/// the Paddle model's trained task prompts.
pub fn contains_formula(region: &PreparedRegion, page_regions: &[PreparedRegion]) -> bool {
    page_regions.iter().any(|formula| {
        // Inline formula quads can cross a paragraph border slightly. Use
        // the fraction of the equation (rather than the much larger text
        // block) covered by the actual quadrilateral crop.
        if formula.route != Route::Formula || formula.region.id == region.region.id {
            return false;
        }
        let area = polygon_area(&formula.region);
        area > 0. && intersection_area(&region.region, &formula.region) / area >= 0.20
    })
}

pub fn model_route(region: &PreparedRegion, page_regions: &[PreparedRegion]) -> ModelRoute {
    match region.route {
        Route::Skip => ModelRoute::Skip,
        Route::Image => ModelRoute::Preserve,
        Route::Ocr
            if matches!(
                region.region.label.as_str(),
                "abstract"
                    | "aside_text"
                    | "content"
                    | "doc_title"
                    | "figure_title"
                    | "footer"
                    | "footnote"
                    | "header"
                    | "number"
                    | "paragraph_title"
                    | "reference"
                    | "reference_content"
                    | "text"
                    | "vertical_text"
            ) =>
        {
            if contains_formula(region, page_regions) {
                ModelRoute::Paddle
            } else {
                ModelRoute::NanoText
            }
        }
        _ => ModelRoute::Paddle,
    }
}

pub struct MultiProcessor {
    nano: OcriaEngine,
    pub region_options: RegionOptions,
}

impl MultiProcessor {
    pub fn new(model_dir: &Path, runtime: &Path, threads: usize) -> Result<Self> {
        let options = OcriaOptions {
            threads,
            ..Default::default()
        };
        Ok(Self {
            nano: OcriaEngine::load(model_dir, Some(runtime), options)?,
            region_options: RegionOptions::default(),
        })
    }
    pub fn with_region_options(mut self, options: RegionOptions) -> Self {
        self.region_options = options;
        self
    }
    /// Keep the footer in the raster when the processor is configured to read it.
    pub fn border_options(&self, mut options: AdaptiveBorder) -> AdaptiveBorder {
        options.remove_footer &= self.region_options.skip_footer;
        options
    }
    pub fn prepare(
        &self,
        image: &RgbImage,
        regions: &[Region],
        save_crop: impl FnMut(usize, &RgbImage) -> Result<String>,
    ) -> Result<PreparedPage> {
        prepare_regions_with_options(image, regions, self.region_options, save_crop)
    }
    /// Runs OCRia's line detector, script router and CTC recognizers in-process
    /// against the existing region crop. No HTTP or document layout model used.
    pub fn recognize_text(&self, image: &RgbImage) -> Result<(String, Vec<OcrResult>)> {
        let mut lines = self
            .nano
            .run(image.as_raw(), image.width(), image.height())?;
        lines.sort_by(|a, b| {
            let ay = (a.bbox[1] + a.bbox[3]) * 0.5;
            let by = (b.bbox[1] + b.bbox[3]) * 0.5;
            ay.total_cmp(&by).then(a.bbox[0].total_cmp(&b.bbox[0]))
        });
        let text = lines
            .iter()
            .map(|r| r.text.as_str())
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        Ok((text, lines))
    }
    /// Reusable live routing with a caller-supplied Paddle backend for other tasks.
    pub fn recognize_region(
        &self,
        region: &PreparedRegion,
        page_regions: &[PreparedRegion],
        jpeg: &[u8],
        paddle: &mut impl Recognizer,
    ) -> Result<Option<RecognitionResponse>> {
        self.recognize_routed(model_route(region, page_regions), region, jpeg, paddle)
    }

    fn recognize_routed(
        &self,
        route: ModelRoute,
        region: &PreparedRegion,
        jpeg: &[u8],
        paddle: &mut impl Recognizer,
    ) -> Result<Option<RecognitionResponse>> {
        match route {
            ModelRoute::NanoText => {
                let image = image::load_from_memory(jpeg)?.into_rgb8();
                let (text, _) = self.recognize_text(&image)?;
                Ok(Some(RecognitionResponse {
                    text,
                    completion_tokens: None,
                    truncated: false,
                }))
            }
            ModelRoute::Paddle => Ok(Some(paddle.recognize(
                region.prompt.as_deref().unwrap_or("OCR:"),
                jpeg,
                region.route,
            )?)),
            _ => Ok(None),
        }
    }
    pub fn recognize_page(
        &self,
        page: PreparedPage,
        paddle: &mut impl Recognizer,
        mut read_crop: impl FnMut(&str) -> Result<Vec<u8>>,
    ) -> Result<RecognizedPage> {
        let start = Instant::now();
        let mut regions = Vec::with_capacity(page.regions.len());
        let routes: Vec<_> = page
            .regions
            .iter()
            .map(|r| model_route(r, &page.regions))
            .collect();
        for (prepared, route) in page.regions.into_iter().zip(routes) {
            let timer = Instant::now();
            let response = match route {
                ModelRoute::NanoText | ModelRoute::Paddle => {
                    let crop = prepared
                        .crop
                        .as_deref()
                        .context("Missing recognition crop")?;
                    self.recognize_routed(route, &prepared, &read_crop(crop)?, paddle)
                }
                _ => Ok(None),
            };
            let mut recognized = RecognizedRegion {
                prepared,
                text: String::new(),
                seconds: timer.elapsed().as_secs_f64(),
                completion_tokens: None,
                truncated: false,
                error: None,
            };
            match response {
                Ok(Some(result)) => {
                    recognized.text = result.text;
                    recognized.completion_tokens = result.completion_tokens;
                    recognized.truncated = result.truncated;
                }
                Ok(None) => {}
                Err(error) => recognized.error = Some(format!("{error:#}")),
            }
            regions.push(recognized);
        }
        Ok(RecognizedPage {
            regions,
            seconds: start.elapsed().as_secs_f64(),
        })
    }
    pub fn stats(&self) -> serde_json::Value {
        self.nano.stats()
    }
}
