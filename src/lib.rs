//! Streaming, composable preprocessing for document image collections.
pub mod backend;
pub mod document_layout;
pub mod document_regions;
pub(crate) mod ocr;
pub mod postprocessing;
pub mod preprocessing;
pub mod processors;
pub use document_layout::{LayoutDetector, LayoutOptions};
pub use preprocessing::{AdaptiveBorder, OrientationCorrector};

use anyhow::{Context, Result};
use backend::DevicePreference;
use image::RgbImage;
use preprocessing::morphology::MorphologyBackend;
use serde_json::Value;
use std::{path::PathBuf, time::Instant};

#[derive(Debug, Clone)]
pub struct PageSource {
    pub pdf: String,
    pub page: usize,
    pub image: PathBuf,
}

#[derive(Clone, Copy)]
enum Stage {
    Orientation,
    Border(AdaptiveBorder),
    Layout(LayoutOptions),
}

pub struct StageResult<'a> {
    pub name: &'static str,
    pub image: &'a RgbImage,
    pub seconds: f64,
    pub metadata: Value,
}

impl StageResult<'_> {
    /// Continue a layout stage directly into the region pipeline.
    pub fn prepare_regions(
        &self,
        save_crop: impl FnMut(usize, &RgbImage) -> Result<String>,
    ) -> Result<document_regions::PreparedPage> {
        self.prepare_regions_with_options(document_regions::RegionOptions::default(), save_crop)
    }

    pub fn prepare_regions_with_options(
        &self,
        options: document_regions::RegionOptions,
        save_crop: impl FnMut(usize, &RgbImage) -> Result<String>,
    ) -> Result<document_regions::PreparedPage> {
        anyhow::ensure!(
            self.name == "layout",
            "Region preparation requires a layout stage"
        );
        let regions: Vec<document_layout::Region> =
            serde_json::from_value(self.metadata["regions"].clone())?;
        document_regions::prepare_regions_with_options(self.image, &regions, options, save_crop)
    }
}

pub struct ImageCollection {
    pages: Vec<PageSource>,
    stages: Vec<Stage>,
    preference: DevicePreference,
}

impl ImageCollection {
    pub fn new(pages: Vec<PageSource>) -> Self {
        Self {
            pages,
            stages: Vec::new(),
            preference: DevicePreference::Auto,
        }
    }

    pub fn correct_orientation(mut self) -> Self {
        self.stages.push(Stage::Orientation);
        self
    }

    pub fn remove_border(mut self, options: AdaptiveBorder) -> Self {
        self.stages.push(Stage::Border(options));
        self
    }

    pub fn detect_layout(mut self, options: LayoutOptions) -> Self {
        self.stages.push(Stage::Layout(options));
        self
    }
    pub fn with_device_preference(mut self, preference: DevicePreference) -> Self {
        self.preference = preference;
        self
    }

    /// Process one source image at a time; emit each intermediate stage before
    /// releasing it, allowing callers to display, save, or analyze the result.
    pub fn run(
        self,
        orientation: &mut OrientationCorrector,
        on_stage: impl FnMut(&PageSource, StageResult<'_>) -> Result<()>,
        on_page_end: impl FnMut(&PageSource, f64) -> Result<()>,
    ) -> Result<()> {
        self.run_with_layout(orientation, None, on_stage, on_page_end)
    }
    pub fn run_with_layout(
        self,
        orientation: &mut OrientationCorrector,
        mut layout: Option<&mut LayoutDetector>,
        mut on_stage: impl FnMut(&PageSource, StageResult<'_>) -> Result<()>,
        mut on_page_end: impl FnMut(&PageSource, f64) -> Result<()>,
    ) -> Result<()> {
        let mut morphology = if self.preference == DevicePreference::Auto {
            MorphologyBackend::auto()
        } else {
            MorphologyBackend::cpu()
        };
        for page in self.pages {
            let page_start = Instant::now();
            let load_start = Instant::now();
            let mut current = image::open(&page.image)?.into_rgb8();
            on_stage(
                &page,
                StageResult {
                    name: "original",
                    image: &current,
                    seconds: load_start.elapsed().as_secs_f64(),
                    metadata: serde_json::json!({"source":"cached JPEG"}),
                },
            )?;
            for stage in &self.stages {
                let start = Instant::now();
                let (name, image, metadata) = match stage {
                    Stage::Orientation => {
                        let (img, meta) = orientation.correct(current)?;
                        ("orientation", img, meta)
                    }
                    Stage::Border(options) => {
                        let (img, meta) = options.crop_with_backend(current, &mut morphology)?;
                        ("blank_border", img, meta)
                    }
                    Stage::Layout(options) => {
                        let detector = layout
                            .as_deref_mut()
                            .context("Layout stage needs a LayoutDetector")?;
                        let meta = detector.detect(&current, *options)?.metadata(*options);
                        ("layout", current, meta)
                    }
                };
                let seconds = start.elapsed().as_secs_f64();
                current = image;
                on_stage(
                    &page,
                    StageResult {
                        name,
                        image: &current,
                        seconds,
                        metadata,
                    },
                )?;
            }
            on_page_end(&page, page_start.elapsed().as_secs_f64())?;
        }
        Ok(())
    }
}
