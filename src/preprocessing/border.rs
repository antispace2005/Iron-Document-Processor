//! Adaptive border and footer detection. Detection runs on a bounded image;
//! the returned crop retains the original pixels.
use super::morphology::MorphologyBackend;
use anyhow::{Result, ensure};
use image::{RgbImage, imageops};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AdaptiveBorder {
    pub threshold: u8,
    pub margin: u32,
    pub min_component_area: usize,
    pub remove_footer: bool,
    pub footer_min_y: f64,
    pub footer_min_gap: f64,
    pub footer_max_height: f64,
    pub detection_max_side: u32,
}
impl Default for AdaptiveBorder {
    fn default() -> Self {
        Self {
            threshold: 20,
            margin: 12,
            min_component_area: 5,
            remove_footer: true,
            footer_min_y: 0.80,
            footer_min_gap: 0.035,
            footer_max_height: 0.075,
            detection_max_side: 1800,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Component {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    area: usize,
}
impl Component {
    fn empty() -> Self {
        Self {
            left: usize::MAX,
            top: usize::MAX,
            right: 0,
            bottom: 0,
            area: 0,
        }
    }
    fn add(&mut self, x: usize, y: usize) {
        self.left = self.left.min(x);
        self.top = self.top.min(y);
        self.right = self.right.max(x + 1);
        self.bottom = self.bottom.max(y + 1);
        self.area += 1;
    }
    fn width(&self) -> usize {
        self.right.saturating_sub(self.left)
    }
    fn height(&self) -> usize {
        self.bottom.saturating_sub(self.top)
    }
}

fn find(parent: &mut [u32], mut id: u32) -> u32 {
    while parent[id as usize] != id {
        let grandparent = parent[parent[id as usize] as usize];
        parent[id as usize] = grandparent;
        id = grandparent;
    }
    id
}

fn connected_components(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, Vec<Component>) {
    let mut labels = vec![0u32; mask.len()];
    let mut parent = vec![0u32];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] == 0 {
                continue;
            }
            let mut neighbors = [0u32; 4];
            if x > 0 {
                neighbors[0] = labels[i - 1];
            }
            if y > 0 {
                if x > 0 {
                    neighbors[1] = labels[i - w - 1];
                }
                neighbors[2] = labels[i - w];
                if x + 1 < w {
                    neighbors[3] = labels[i - w + 1];
                }
            }
            let mut id = 0;
            for neighbor in neighbors.into_iter().filter(|&v| v != 0) {
                let root = find(&mut parent, neighbor);
                if id == 0 {
                    id = root;
                } else if id != root {
                    let (small, large) = (id.min(root), id.max(root));
                    parent[large as usize] = small;
                    id = small;
                }
            }
            if id == 0 {
                id = parent.len() as u32;
                parent.push(id);
            }
            labels[i] = id;
        }
    }
    for id in 1..parent.len() {
        parent[id] = find(&mut parent, id as u32);
    }
    let mut stats = vec![Component::empty(); parent.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if labels[i] != 0 {
                let root = parent[labels[i] as usize];
                labels[i] = root;
                stats[root as usize].add(x, y);
            }
        }
    }
    (labels, stats)
}

fn quantile(hist: &[usize], q: f64) -> f64 {
    let total: usize = hist.iter().sum();
    let rank = (total.saturating_sub(1)) as f64 * q;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    let mut cumulative = 0;
    let mut a = 0;
    for (i, &n) in hist.iter().enumerate() {
        let before = cumulative;
        cumulative += n;
        if before <= low && low < cumulative {
            a = i;
        }
        if high < cumulative {
            return a as f64 + (i as f64 - a as f64) * rank.fract();
        }
    }
    0.0
}

fn background_range(rgb: &RgbImage) -> ([f64; 3], [f64; 3], [f64; 3], f64) {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let edge = (w.min(h) / 25).max(1);
    let raw = rgb.as_raw();
    let mut border = Vec::with_capacity(2 * edge * (w + h));
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let pixel = [raw[i], raw[i + 1], raw[i + 2]];
            if y < edge {
                border.push(pixel);
            }
            if y >= h - edge {
                border.push(pixel);
            }
            if x < edge {
                border.push(pixel);
            }
            if x >= w - edge {
                border.push(pixel);
            }
        }
    }
    let mut lum = [0usize; 766];
    for p in &border {
        lum[p.iter().map(|&v| v as usize).sum::<usize>()] += 1;
    }
    let min_lum = quantile(&lum, 0.45);
    let mut channels = [[0usize; 256]; 3];
    let mut chroma = [0usize; 256];
    for p in border {
        if p.iter().map(|&v| v as usize).sum::<usize>() as f64 >= min_lum {
            for c in 0..3 {
                channels[c][p[c] as usize] += 1;
            }
            chroma[(p.iter().max().unwrap() - p.iter().min().unwrap()) as usize] += 1;
        }
    }
    (
        channels.each_ref().map(|c| quantile(c, 0.02)),
        channels.each_ref().map(|c| quantile(c, 0.98)),
        channels.each_ref().map(|c| quantile(c, 0.50)),
        quantile(&chroma, 0.98),
    )
}

// Separable rectangular morphology with block prefix/suffix extrema.
// Independent rows can run on the configured Rayon thread pool.
fn row_extreme<const MAX: bool>(src: &[u8], w: usize, k: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let choose = |a: u8, b: u8| if MAX { a.max(b) } else { a.min(b) };
    src.par_chunks(w).zip(dst.par_chunks_mut(w)).for_each_init(
        || (vec![0u8; w], vec![0u8; w]),
        |(prefix, suffix), (row, out)| {
            for start in (0..w).step_by(k) {
                let end = (start + k).min(w);
                prefix[start] = row[start];
                for i in start + 1..end {
                    prefix[i] = choose(prefix[i - 1], row[i]);
                }
                suffix[end - 1] = row[end - 1];
                for i in (start..end - 1).rev() {
                    suffix[i] = choose(suffix[i + 1], row[i]);
                }
            }
            let r = k / 2;
            for (i, value) in out.iter_mut().enumerate() {
                let left = i.saturating_sub(r);
                let right = (i + r).min(w - 1);
                *value = if left / k == right / k {
                    if left % k == 0 {
                        prefix[right]
                    } else {
                        suffix[left]
                    }
                } else {
                    choose(suffix[left], prefix[right])
                };
            }
        },
    );
    dst
}

fn transpose(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    // Block the transposition in each destination row for bounded memory access.
    dst.par_chunks_mut(h).enumerate().for_each(|(x, row)| {
        for y in 0..h {
            row[y] = src[y * w + x];
        }
    });
    dst
}

fn close(gray: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let horizontal = row_extreme::<true>(gray, w, k);
    let transposed = transpose(&horizontal, w, h);
    let vertical = row_extreme::<true>(&transposed, h, k);
    let eroded_vertical = row_extreme::<false>(&vertical, h, k);
    let normal = transpose(&eroded_vertical, h, w);
    row_extreme::<false>(&normal, w, k)
}

// Area resampling with separable weighted coverage. It matches the
// downsampling convention used by OpenCV's area interpolation.
fn area_resize(image: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = (image.width() as usize, image.height() as usize);
    let (dw, dh) = (w as usize, h as usize);
    let contributions = |from: usize, to: usize| -> Vec<Vec<(usize, f32)>> {
        let ratio = from as f64 / to as f64;
        (0..to)
            .map(|i| {
                let left = i as f64 * ratio;
                let right = (i + 1) as f64 * ratio;
                (left.floor() as usize..(right.ceil() as usize).min(from))
                    .map(|p| {
                        (
                            p,
                            ((right.min((p + 1) as f64) - left.max(p as f64)) / ratio) as f32,
                        )
                    })
                    .collect()
            })
            .collect()
    };
    let xs = contributions(sw, dw);
    let ys = contributions(sh, dh);
    let input = image.as_raw();
    let mut temp = vec![0f32; sh * dw * 3];
    temp.par_chunks_mut(dw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, weights) in xs.iter().enumerate() {
                let mut rgb = [0f32; 3];
                for &(ix, coef) in weights {
                    let i = (y * sw + ix) * 3;
                    for c in 0..3 {
                        rgb[c] += input[i + c] as f32 * coef;
                    }
                }
                row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
            }
        });
    let mut out = vec![0u8; dh * dw * 3];
    out.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
        for i in 0..row.len() {
            let value: f32 = ys[y]
                .iter()
                .map(|&(iy, coef)| temp[iy * dw * 3 + i] * coef)
                .sum();
            row[i] = value.round().clamp(0., 255.) as u8;
        }
    });
    RgbImage::from_raw(w, h, out).unwrap()
}

fn projection_groups(
    values: &[usize],
    minimum: usize,
    max_gap: usize,
    min_mass: usize,
) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut begin = None;
    let mut end = 0;
    let mut mass = 0;
    for (i, &v) in values.iter().enumerate() {
        if v < minimum {
            continue;
        }
        if let Some(start) = begin {
            if i - end > max_gap {
                if mass >= min_mass {
                    result.push((start, end + 1));
                }
                begin = Some(i);
                mass = 0;
            }
        } else {
            begin = Some(i);
        }
        end = i;
        mass += v;
    }
    if let Some(start) = begin {
        if mass >= min_mass {
            result.push((start, end + 1));
        }
    }
    result
}

fn crop_metadata(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

impl AdaptiveBorder {
    pub fn crop(&self, source: RgbImage) -> Result<(RgbImage, Value)> {
        self.crop_with_backend(source, &mut MorphologyBackend::cpu())
    }
    pub fn crop_with_backend(
        &self,
        source: RgbImage,
        backend: &mut MorphologyBackend,
    ) -> Result<(RgbImage, Value)> {
        ensure!(source.width() > 0 && source.height() > 0, "Empty image");
        ensure!(
            self.detection_max_side >= 224 && self.min_component_area >= 1,
            "Invalid border options"
        );
        ensure!(
            (0.0..1.0).contains(&self.footer_min_y)
                && self.footer_min_y > 0.0
                && (0.0..1.0).contains(&self.footer_min_gap)
                && self.footer_min_gap > 0.0
                && (0.0..1.0).contains(&self.footer_max_height)
                && self.footer_max_height > 0.0,
            "Invalid footer options"
        );
        let (ow, oh) = (source.width(), source.height());
        let scale = (self.detection_max_side as f64 / ow.max(oh) as f64).min(1.0);
        let (w, h) = (
            (ow as f64 * scale).round_ties_even().max(1.0) as usize,
            (oh as f64 * scale).round_ties_even().max(1.0) as usize,
        );
        let resized = if scale < 1.0 {
            Cow::Owned(area_resize(&source, w as u32, h as u32))
        } else {
            Cow::Borrowed(&source)
        };
        let (low, high, bg, chroma) = background_range(&resized);
        let color_spread = high.iter().zip(low).map(|(a, b)| a - b).sum::<f64>() / 3.0;
        let threshold = (self.threshold as f64 + color_spread * 0.22)
            .clamp(
                self.threshold as f64,
                self.threshold.saturating_add(17) as f64,
            )
            .round_ties_even() as u8;
        let very_dark = (low.iter().sum::<f64>() / 3.0 - 85.0).min(155.0);
        let colorful = (chroma + 25.0).max(40.0);
        let gray: Vec<u8> = resized
            .as_raw()
            .par_chunks_exact(3)
            .map(|p| {
                ((p[0] as u32 * 9798 + p[1] as u32 * 19235 + p[2] as u32 * 3735 + 16384) >> 15)
                    as u8
            })
            .collect();
        let kernel = ((w.min(h) as f64 * 0.033).round_ties_even() as usize | 1).max(15);
        let light = backend.close(&gray, w, h, kernel, || close(&gray, w, h, kernel));
        let fg: Vec<u8> = resized
            .as_raw()
            .par_chunks_exact(3)
            .zip(gray.par_iter())
            .zip(light.par_iter())
            .map(|((p, &g), &b)| {
                let min = p[0].min(p[1]).min(p[2]);
                let max = p[0].max(p[1]).max(p[2]);
                u8::from(
                    b.saturating_sub(g) >= threshold
                        || (g as f64) < very_dark
                        || ((max - min) as f64) > colorful,
                )
            })
            .collect();
        drop(resized);
        let (labels, stats) = connected_components(&fg, w, h);
        let keep: Vec<u8> = stats
            .iter()
            .map(|c| {
                if c.area < self.min_component_area {
                    return 0;
                }
                let (cw, ch) = (c.width(), c.height());
                let (wf, hf) = (w as f64, h as f64);
                let ve = ((c.left as f64) < wf * 0.018 || (c.right as f64) > wf * 0.982)
                    && (cw as f64) < wf * 0.055;
                let he = ((c.top as f64) < hf * 0.018 || (c.bottom as f64) > hf * 0.982)
                    && (ch as f64) < hf * 0.035;
                u8::from(
                    !((ve && (ch > 4 * cw || c.area < 1000))
                        || (he && (cw > 4 * ch || c.area < 1000))),
                )
            })
            .collect();
        let mask: Vec<u8> = labels.par_iter().map(|&id| keep[id as usize]).collect();
        let inset = ((w as f64 * 0.025).round_ties_even() as usize).max(1);
        let row_activity: Vec<usize> = mask
            .par_chunks(w)
            .map(|row| {
                (if w > 2 * inset {
                    &row[inset..w - inset]
                } else {
                    row
                })
                .iter()
                .map(|&v| v as usize)
                .sum()
            })
            .collect();
        let mass = ((w * h) as f64 * 0.0001).round_ties_even().max(60.0) as usize;
        let mut rows = projection_groups(
            &row_activity,
            (w as f64 * 0.003).round_ties_even().max(4.0) as usize,
            (h as f64 * 0.008).round_ties_even().max(5.0) as usize,
            mass,
        );
        let mut metadata = json!({
            "background_rgb":bg.map(crop_metadata),
            "background_range_low_rgb":low.map(crop_metadata),
            "background_range_high_rgb":high.map(crop_metadata),
            "local_contrast_threshold":threshold,"margin_px":self.margin,"footer_removed":false,
            "footer_candidate":null,"detection_size":[w,h],
            "changed":false,"area_removed_percent":0.0, "morphology_backend":backend.name(), "backend_selection":backend.reason()
        });
        if rows.is_empty() {
            metadata["reason"] = json!("no reliable foreground");
            return Ok((source, metadata));
        }
        if rows.len() > 1 {
            let (start, end) = *rows.last().unwrap();
            let gap = start - rows[rows.len() - 2].1;
            let mut first = w;
            let mut last = 0;
            for row in mask[start * w..end * w].chunks(w) {
                for (x, &v) in row.iter().enumerate().filter(|&(_, v)| *v != 0) {
                    let _ = v;
                    first = first.min(x);
                    last = last.max(x + 1);
                }
            }
            let band_width = last.saturating_sub(first);
            if start as f64 >= self.footer_min_y * h as f64
                && (end - start) as f64 <= self.footer_max_height * h as f64
                && gap as f64 >= self.footer_min_gap * h as f64
                && band_width > 0
                && band_width as f64 <= 0.85 * w as f64
            {
                let lo = start.saturating_sub(2);
                let hi = (end + 2).min(h);
                let band = &gray[lo * w..hi * w];
                let closed = close(band, w, hi - lo, kernel);
                let band_mask: Vec<u8> = band
                    .iter()
                    .zip(&closed)
                    .map(|(&g, &b)| u8::from(b.saturating_sub(g) > threshold))
                    .collect();
                let (_, components) = connected_components(&band_mask, w, hi - lo);
                let mut text_x = Vec::new();
                let mut widest = 0;
                for c in components
                    .iter()
                    .filter(|c| c.area >= self.min_component_area)
                {
                    widest = widest.max(c.width());
                    if c.width() > 1
                        && c.height() >= 3
                        && (c.height() as f64) < 0.025 * h as f64
                        && (c.width() as f64) < 0.04 * w as f64
                    {
                        text_x.push(c.left);
                    }
                }
                text_x.sort_unstable();
                let count = text_x.len();
                let separated = count >= 6
                    && text_x
                        .windows(2)
                        .any(|v| (v[1] - v[0]) as f64 > 0.2 * w as f64);
                let enough = if start as f64 >= 0.9 * h as f64 {
                    count >= 10 || separated
                } else {
                    count >= 20
                };
                let thin =
                    start as f64 >= 0.98 * h as f64 && (end - start) as f64 <= 0.004 * h as f64;
                let confirmed =
                    thin || (enough && (widest as f64 <= 0.35 * w as f64 || count >= 35));
                metadata["footer_candidate"] = json!({
                    "top":(start as f64/scale).round_ties_even() as usize,
                    "bottom":(end as f64/scale).round_ties_even() as usize,
                    "preceding_blank_gap_px":(gap as f64/scale).round_ties_even() as usize,
                    "height_fraction":(end-start) as f64/h as f64,
                    "text_like_components":count,"widest_component_fraction":widest as f64/w as f64,
                    "confirmed_by_geometry":confirmed
                });
                if self.remove_footer && confirmed {
                    rows.pop();
                    metadata["footer_removed"] = json!(true);
                }
            }
        }
        let top = rows[0].0;
        let bottom = rows.last().unwrap().1;
        let columns = mask[top * w..bottom * w]
            .chunks(w)
            .fold(vec![0usize; w], |mut sums, row| {
                for (s, &p) in sums.iter_mut().zip(row) {
                    *s += p as usize;
                }
                sums
            });
        let groups = projection_groups(
            &columns,
            (h as f64 * 0.003).round_ties_even().max(4.0) as usize,
            (w as f64 * 0.008).round_ties_even().max(5.0) as usize,
            mass,
        );
        if groups.is_empty() {
            metadata["reason"] = json!("no reliable horizontal bounds");
            metadata["footer_removed"] = json!(false);
            return Ok((source, metadata));
        }
        let (sx, sy) = (ow as f64 / w as f64, oh as f64 / h as f64);
        let x1 = ((groups[0].0 as f64 * sx).floor() as u32).saturating_sub(self.margin);
        let y1 = ((top as f64 * sy).floor() as u32).saturating_sub(self.margin);
        let x2 = ((groups.last().unwrap().1 as f64 * sx).ceil() as u32)
            .saturating_add(self.margin)
            .min(ow);
        let y2 = ((bottom as f64 * sy).ceil() as u32)
            .saturating_add(self.margin)
            .min(oh);
        let changed = [x1, y1, x2, y2] != [0, 0, ow, oh];
        metadata["crop_box"] = json!([x1, y1, x2, y2]);
        metadata["changed"] = json!(changed);
        metadata["area_removed_percent"] =
            json!(100.0 * (1.0 - (x2 - x1) as f64 * (y2 - y1) as f64 / (ow as f64 * oh as f64)));
        Ok((
            if changed {
                imageops::crop_imm(&source, x1, y1, x2 - x1, y2 - y1).to_image()
            } else {
                source
            },
            metadata,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn morphology_matches_direct_scan() {
        let w = 31;
        let h = 17;
        let image: Vec<u8> = (0..w * h).map(|i| ((i * 77 + i / 3) % 256) as u8).collect();
        for k in [1, 3, 7, 19, 35] {
            let out = close(&image, w, h, k);
            let r = k / 2;
            let direct = |pixels: &[u8], max: bool| -> Vec<u8> {
                (0..pixels.len())
                    .map(|i| {
                        let (x, y) = (i % w, i / w);
                        let mut v = if max { 0u8 } else { 255 };
                        for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                            for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                                v = if max {
                                    v.max(pixels[yy * w + xx])
                                } else {
                                    v.min(pixels[yy * w + xx])
                                };
                            }
                        }
                        v
                    })
                    .collect()
            };
            assert_eq!(out, direct(&direct(&image, true), false));
        }
    }
    #[test]
    fn crop_preserves_colored_paper_and_ink() {
        let mut im = RgbImage::from_pixel(300, 200, image::Rgb([238, 231, 212]));
        for y in 40..151 {
            for x in 60..241 {
                im.put_pixel(x, y, image::Rgb([15, 30, 45]));
            }
        }
        let (cropped, meta) = AdaptiveBorder::default().crop(im).unwrap();
        assert_eq!(meta["crop_box"], json!([48, 28, 253, 163]));
        assert_eq!(cropped.dimensions(), (205, 135));
    }
}
