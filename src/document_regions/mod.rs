//! Region rectification, recognition routing and page reconstruction.
pub mod recognition;
use crate::document_layout::Region;
use anyhow::{Context, Result, ensure};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Ocr,
    Formula,
    Table,
    Chart,
    Image,
    Skip,
}
impl Route {
    pub fn for_label(label: &str) -> Self {
        match label {
            "header" | "header_image" | "footer" | "footer_image" | "number" => Self::Skip,
            "table" => Self::Table,
            "display_formula" | "inline_formula" => Self::Formula,
            "chart" => Self::Chart,
            "image" | "seal" => Self::Image,
            _ => Self::Ocr,
        }
    }
    pub fn prompt(self) -> Option<&'static str> {
        match self {
            Self::Ocr => Some("OCR:"),
            Self::Formula => Some("Formula Recognition:"),
            Self::Table => Some("Table Recognition:"),
            Self::Chart => Some("Chart Recognition:"),
            Self::Image | Self::Skip => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RegionOptions {
    pub skip_header: bool,
    pub skip_footer: bool,
}
impl Default for RegionOptions {
    fn default() -> Self {
        Self {
            skip_header: true,
            skip_footer: true,
        }
    }
}
impl RegionOptions {
    fn route(self, region: &Region, page_height: u32) -> Route {
        match region.label.as_str() {
            "header" => {
                if self.skip_header {
                    Route::Skip
                } else {
                    Route::Ocr
                }
            }
            "header_image" => {
                if self.skip_header {
                    Route::Skip
                } else {
                    Route::Image
                }
            }
            "footer" => {
                if self.skip_footer {
                    Route::Skip
                } else {
                    Route::Ocr
                }
            }
            "footer_image" => {
                if self.skip_footer {
                    Route::Skip
                } else {
                    Route::Image
                }
            }
            "number" => {
                let in_header = (region.bbox[1] + region.bbox[3]) * 0.5 < page_height as f64 * 0.5;
                if (in_header && self.skip_header) || (!in_header && self.skip_footer) {
                    Route::Skip
                } else {
                    Route::Ocr
                }
            }
            other => Route::for_label(other),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedRegion {
    #[serde(flatten)]
    pub region: Region,
    pub route: Route,
    pub excluded_reason: Option<String>,
    pub prompt: Option<String>,
    pub crop: Option<String>,
    pub crop_width: u32,
    pub crop_height: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecognizedRegion {
    #[serde(flatten)]
    pub prepared: PreparedRegion,
    pub text: String,
    pub seconds: f64,
    pub completion_tokens: Option<u64>,
    pub truncated: bool,
    pub error: Option<String>,
}

pub struct PreparedPage {
    pub regions: Vec<PreparedRegion>,
    pub seconds: f64,
}
pub struct RecognizedPage {
    pub regions: Vec<RecognizedRegion>,
    pub seconds: f64,
}
#[derive(Serialize)]
pub struct AssembledPage {
    pub blocks: Vec<RecognizedRegion>,
    pub markdown: String,
    pub seconds: f64,
}

/// A wide, shallow peripheral table containing a detected header/footer
/// or page number is usually a document metadata grid. Exclude its nested
/// detections too, but keep independent content outside that grid.
fn peripheral_tables<'a>(
    image: &RgbImage,
    regions: &'a [Region],
    options: RegionOptions,
) -> Vec<&'a Region> {
    let height = image.height() as f64;
    let width = image.width() as f64;
    regions
        .iter()
        .filter(|table| {
            if table.label != "table" {
                return false;
            }
            let [left, top, right, bottom] = table.bbox;
            let peripheral = (options.skip_header && bottom <= height * 0.30)
                || (options.skip_footer && top >= height * 0.75);
            peripheral
                && right - left >= width * 0.50
                && bottom - top <= height * 0.20
                && regions.iter().any(|seed| {
                    options.route(seed, image.height()) == Route::Skip
                        && intersection_ratio(seed, table) >= 0.40
                })
        })
        .collect()
}

fn intersection_ratio(region: &Region, container: &Region) -> f64 {
    let [x0, y0, x1, y1] = region.bbox;
    let [a0, b0, a1, b1] = container.bbox;
    let overlap = (x1.min(a1) - x0.max(a0)).max(0.) * (y1.min(b1) - y0.max(b0)).max(0.);
    overlap / ((x1 - x0) * (y1 - y0)).max(1.)
}

pub fn prepare_regions(
    image: &RgbImage,
    regions: &[Region],
    save_crop: impl FnMut(usize, &RgbImage) -> Result<String>,
) -> Result<PreparedPage> {
    prepare_regions_with_options(image, regions, RegionOptions::default(), save_crop)
}

pub fn prepare_regions_with_options(
    image: &RgbImage,
    regions: &[Region],
    options: RegionOptions,
    mut save_crop: impl FnMut(usize, &RgbImage) -> Result<String>,
) -> Result<PreparedPage> {
    let start = Instant::now();
    let mut ordered = regions.to_vec();
    ordered.sort_by_key(|r| r.reading_order);
    let excluded = peripheral_tables(image, regions, options);
    let mut prepared = Vec::with_capacity(ordered.len());
    for region in ordered {
        let direct = options.route(&region, image.height());
        let excluded_reason = if direct == Route::Skip {
            Some("header, footer or page number")
        } else if excluded
            .iter()
            .any(|table| table.id == region.id || intersection_ratio(&region, table) >= 0.80)
        {
            Some("inside detected header or footer table")
        } else {
            None
        };
        let route = if excluded_reason.is_some() {
            Route::Skip
        } else {
            direct
        };
        let (crop, crop_width, crop_height) = if route == Route::Skip {
            (None, 0, 0)
        } else {
            let cropped = rectify_region(image, &region)?;
            (
                Some(save_crop(region.id, &cropped)?),
                cropped.width(),
                cropped.height(),
            )
        };
        prepared.push(PreparedRegion {
            region,
            route,
            excluded_reason: excluded_reason.map(str::to_owned),
            prompt: route.prompt().map(str::to_owned),
            crop,
            crop_width,
            crop_height,
        });
    }
    Ok(PreparedPage {
        regions: prepared,
        seconds: start.elapsed().as_secs_f64(),
    })
}

impl PreparedPage {
    pub fn recognize(
        self,
        recognizer: &mut impl recognition::Recognizer,
        mut read_crop: impl FnMut(&str) -> Result<Vec<u8>>,
        mut on_region: impl FnMut(&RecognizedRegion) -> Result<()>,
    ) -> Result<RecognizedPage> {
        let start = Instant::now();
        let mut regions = Vec::with_capacity(self.regions.len());
        for prepared in self.regions {
            let timer = Instant::now();
            let mut result = RecognizedRegion {
                prepared,
                text: String::new(),
                seconds: 0.0,
                completion_tokens: None,
                truncated: false,
                error: None,
            };
            if let Some(prompt) = result.prepared.prompt.as_deref() {
                let crop = result.prepared.crop.as_deref().context("Missing crop")?;
                match recognizer.recognize(prompt, &read_crop(crop)?, result.prepared.route) {
                    Ok(response) => {
                        result.text = response.text;
                        result.completion_tokens = response.completion_tokens;
                        result.truncated = response.truncated;
                    }
                    Err(error) => result.error = Some(format!("{error:#}")),
                }
            }
            result.seconds = timer.elapsed().as_secs_f64();
            on_region(&result)?;
            regions.push(result);
        }
        Ok(RecognizedPage {
            regions,
            seconds: start.elapsed().as_secs_f64(),
        })
    }
}

impl RecognizedPage {
    pub fn assemble(self) -> AssembledPage {
        let start = Instant::now();
        let blocks: Vec<_> = self
            .regions
            .into_iter()
            .filter(|r| r.prepared.route != Route::Skip)
            .collect();
        let mut sections = Vec::new();
        for block in &blocks {
            let label = block.prepared.region.label.as_str();
            let text = block.text.trim();
            let section = if let Some(error) = &block.error {
                format!(
                    "[Recognition error for region {}: {}]",
                    block.prepared.region.id, error
                )
            } else {
                match block.prepared.route {
                    Route::Image => format!(
                        "![{}]({})",
                        label,
                        block.prepared.crop.as_deref().unwrap_or("")
                    ),
                    Route::Table => otsl_to_html(text).unwrap_or_else(|| text.to_owned()),
                    Route::Chart => format!(
                        "![Chart]({})\n\n{}",
                        block.prepared.crop.as_deref().unwrap_or(""),
                        text
                    ),
                    Route::Formula => {
                        if let Some(formula) =
                            text.strip_prefix("\\[").and_then(|v| v.strip_suffix("\\]"))
                        {
                            format!("$$\n{formula}\n$$")
                        } else if let Some(formula) =
                            text.strip_prefix("\\(").and_then(|v| v.strip_suffix("\\)"))
                        {
                            format!("{}{}{}", '$', formula, '$')
                        } else if text.starts_with('$') {
                            text.to_owned()
                        } else {
                            format!("$$\n{text}\n$$")
                        }
                    }
                    Route::Ocr if matches!(label, "doc_title" | "paragraph_title") => {
                        format!("## {text}")
                    }
                    _ => text.to_owned(),
                }
            };
            sections.push(section);
        }
        AssembledPage {
            blocks,
            markdown: sections.join("\n\n"),
            seconds: start.elapsed().as_secs_f64(),
        }
    }
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Project the detected quadrilateral onto a rectangular crop. Sample with
/// bilinear interpolation, using white for pixels beyond the actual page.
pub fn rectify_region(image: &RgbImage, region: &Region) -> Result<RgbImage> {
    let [a, b, c, d] = region.quad;
    ensure!(
        region.quad.iter().flatten().all(|v| v.is_finite()),
        "Invalid quadrilateral"
    );
    let w = distance(a, b)
        .max(distance(d, c))
        .ceil()
        .clamp(1., image.width() as f64) as u32;
    let h = distance(a, d)
        .max(distance(b, c))
        .ceil()
        .clamp(1., image.height() as f64) as u32;
    let dx1 = b[0] - c[0];
    let dx2 = d[0] - c[0];
    let dx3 = a[0] - b[0] + c[0] - d[0];
    let dy1 = b[1] - c[1];
    let dy2 = d[1] - c[1];
    let dy3 = a[1] - b[1] + c[1] - d[1];
    let determinant = dx1 * dy2 - dx2 * dy1;
    let (g, k) = if determinant.abs() > 1e-8 {
        (
            (dx3 * dy2 - dx2 * dy3) / determinant,
            (dx1 * dy3 - dx3 * dy1) / determinant,
        )
    } else {
        (0., 0.)
    };
    let xx = b[0] - a[0] + g * b[0];
    let xy = d[0] - a[0] + k * d[0];
    let yx = b[1] - a[1] + g * b[1];
    let yy = d[1] - a[1] + k * d[1];
    Ok(RgbImage::from_fn(w, h, |x, y| {
        let u = (x as f64 + 0.5) / w as f64;
        let v = (y as f64 + 0.5) / h as f64;
        let den = 1. + g * u + k * v;
        if den.abs() < 1e-8 {
            return Rgb([255; 3]);
        }
        let sx = (a[0] + xx * u + xy * v) / den;
        let sy = (a[1] + yx * u + yy * v) / den;
        sample(image, sx, sy)
    }))
}

fn sample(image: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    if x < 0. || y < 0. || x >= image.width() as f64 || y >= image.height() as f64 {
        return Rgb([255; 3]);
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let u = x - x0 as f64;
    let v = y - y0 as f64;
    let p = image.get_pixel(x0, y0);
    let q = image.get_pixel(x1, y0);
    let r = image.get_pixel(x0, y1);
    let s = image.get_pixel(x1, y1);
    Rgb(std::array::from_fn(|i| {
        ((1. - v) * ((1. - u) * p[i] as f64 + u * q[i] as f64)
            + v * ((1. - u) * r[i] as f64 + u * s[i] as f64))
            .round() as u8
    }))
}

/// Convert PaddleOCR's OTSL grid into an HTML table for the exported Markdown.
fn otsl_to_html(text: &str) -> Option<String> {
    let tokens = ["<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<nl>"];
    let mut rows: Vec<Vec<(&str, &str)>> = vec![Vec::new()];
    let mut rest = text;
    while let Some((offset, token)) = tokens
        .iter()
        .filter_map(|&token| rest.find(token).map(|offset| (offset, token)))
        .min_by_key(|x| x.0)
    {
        rest = &rest[offset + token.len()..];
        let next = tokens
            .iter()
            .filter_map(|token| rest.find(token))
            .min()
            .unwrap_or(rest.len());
        let content = rest[..next].trim();
        if token == "<nl>" {
            rows.push(Vec::new());
        } else {
            rows.last_mut().unwrap().push((token, content));
        }
        rest = &rest[next..];
    }
    if rows.iter().all(Vec::is_empty) {
        return None;
    }
    let mut html = String::from("<table>\n");
    for (y, row) in rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        html.push_str("<tr>");
        for (x, (token, content)) in row.iter().enumerate() {
            if matches!(*token, "<lcel>" | "<ucel>" | "<xcel>") {
                continue;
            }
            let mut colspan = 1;
            while row.get(x + colspan).is_some_and(|cell| cell.0 == "<lcel>") {
                colspan += 1;
            }
            let mut rowspan = 1;
            while rows
                .get(y + rowspan)
                .and_then(|row| row.get(x))
                .is_some_and(|cell| cell.0 == "<ucel>")
            {
                rowspan += 1;
            }
            let escaped = content
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            html.push_str(&format!(
                "<td colspan=\"{colspan}\" rowspan=\"{rowspan}\">{escaped}</td>"
            ));
        }
        html.push_str("</tr>\n");
    }
    html.push_str("</table>");
    Some(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(id: usize, label: &str, bbox: [f64; 4]) -> Region {
        let [x0, y0, x1, y1] = bbox;
        Region {
            id,
            class_id: 0,
            label: label.to_owned(),
            score: 1.,
            query_id: id,
            reading_order: id,
            quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            bbox,
            crop_box: bbox.map(|x| x as u32),
        }
    }

    #[test]
    fn metadata_grid_is_filtered_before_crops_but_body_table_is_retained() {
        let image = RgbImage::from_pixel(1000, 1000, Rgb([255; 3]));
        let regions = vec![
            region(0, "header", [300., 15., 700., 50.]),
            region(1, "table", [20., 10., 980., 180.]),
            region(2, "text", [100., 90., 600., 130.]),
            region(3, "table", [20., 210., 980., 350.]),
            region(4, "chart", [100., 380., 900., 700.]),
            region(5, "footer", [20., 970., 980., 999.]),
        ];
        let mut cropped = vec![];
        let page = prepare_regions(&image, &regions, |id, _| {
            cropped.push(id);
            Ok(format!("{id}.jpg"))
        })
        .unwrap();
        assert_eq!(cropped, vec![3, 4]);
        assert_eq!(page.regions[3].route, Route::Table);
        assert_eq!(
            page.regions[4].prompt.as_deref(),
            Some("Chart Recognition:")
        );
        assert_eq!(page.regions[3].crop_width, 960);
        assert_eq!(page.regions[3].crop_height, 140);
    }

    #[test]
    fn converts_otsl_spans_and_escapes_cell_content() {
        let html = otsl_to_html("<fcel>A & B<lcel><nl><fcel>1<fcel>2<nl>").unwrap();
        assert!(html.contains("colspan=\"2\" rowspan=\"1\">A &amp; B</td>"));
        assert!(html.contains(">1</td>"));
        assert!(html.contains(">2</td>"));
    }

    #[test]
    fn footer_and_header_are_independent_and_formulas_stay_specialized() {
        use crate::processors::{ModelRoute, model_route};
        let image = RgbImage::from_pixel(100, 100, Rgb([255; 3]));
        let regions = vec![
            region(0, "header", [10., 1., 90., 10.]),
            region(1, "text", [10., 20., 90., 30.]),
            region(2, "display_formula", [10., 40., 90., 50.]),
            region(3, "footer", [10., 90., 90., 99.]),
        ];
        let page = prepare_regions_with_options(
            &image,
            &regions,
            RegionOptions {
                skip_header: true,
                skip_footer: false,
            },
            |id, _| Ok(format!("{id}.jpg")),
        )
        .unwrap();
        assert_eq!(
            model_route(&page.regions[0], &page.regions),
            ModelRoute::Skip
        );
        assert_eq!(
            model_route(&page.regions[1], &page.regions),
            ModelRoute::NanoText
        );
        assert_eq!(
            model_route(&page.regions[2], &page.regions),
            ModelRoute::Paddle
        );
        assert_eq!(
            model_route(&page.regions[3], &page.regions),
            ModelRoute::NanoText
        );
        let page = prepare_regions_with_options(
            &image,
            &regions,
            RegionOptions {
                skip_header: false,
                skip_footer: true,
            },
            |id, _| Ok(format!("{id}.jpg")),
        )
        .unwrap();
        assert_eq!(
            model_route(&page.regions[0], &page.regions),
            ModelRoute::NanoText
        );
        assert_eq!(
            model_route(&page.regions[3], &page.regions),
            ModelRoute::Skip
        );
    }

    #[test]
    fn text_containing_a_detected_formula_routes_to_paddle() {
        use crate::processors::{ModelRoute, model_route};
        let image = RgbImage::from_pixel(200, 200, Rgb([255; 3]));
        let regions = vec![
            region(0, "text", [10., 20., 190., 80.]),
            region(1, "inline_formula", [40., 35., 80., 50.]),
            region(2, "text", [10., 100., 190., 115.]),
            region(3, "display_formula", [20., 120., 80., 140.]),
        ];
        let page = prepare_regions(&image, &regions, |id, _| Ok(format!("{id}.jpg"))).unwrap();
        assert_eq!(
            model_route(&page.regions[0], &page.regions),
            ModelRoute::Paddle
        );
        assert_eq!(
            model_route(&page.regions[1], &page.regions),
            ModelRoute::Paddle
        );
        assert_eq!(
            model_route(&page.regions[2], &page.regions),
            ModelRoute::NanoText
        );
        assert_eq!(
            model_route(&page.regions[3], &page.regions),
            ModelRoute::Paddle
        );
    }
}
