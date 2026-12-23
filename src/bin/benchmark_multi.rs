//! Compare locally recognized Nano text against imported Paddle region results.
//! Specialized Paddle results are reused verbatim; no API or Paddle inference.
use anyhow::{Context, Result, ensure};
use iron_processor::{
    document_regions::{RecognizedPage, RecognizedRegion, RegionOptions},
    processors::{ModelRoute, MultiProcessor, model_route},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}
fn write(path: &Path, data: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(data)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}
fn relative(root: &Path, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("Invalid path")?
        .to_owned())
}
fn rss_mib() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return 0.;
    }
    unsafe { usage.assume_init() }.ru_maxrss as f64 / 1024.
}
fn sum(pages: &[Value], key: &str) -> f64 {
    pages
        .iter()
        .filter_map(|p| p["hybrid_metrics"][key].as_f64())
        .sum()
}
fn named_regions(regions: &[RecognizedRegion], models: &HashMap<usize, &str>) -> Result<Value> {
    let mut values = serde_json::to_value(regions)?;
    for region in values.as_array_mut().context("Invalid region list")? {
        if let Some(id) = region["id"].as_u64() {
            region["source_model"] =
                json!(models.get(&(id as usize)).copied().unwrap_or("Excluded"));
        }
    }
    Ok(values)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 6,
        "Usage: benchmark_multi VIEWER_ROOT PADDLE_MANIFEST ORT_LIBRARY NANO_MODEL_DIR HYBRID_RUN_ID COMPARISON_RUN_ID"
    );
    let root = PathBuf::from(&args[0]).canonicalize()?;
    let reference_path = PathBuf::from(&args[1]);
    let reference = read(&reference_path)?;
    let source = reference["pages"].as_array().context("No Paddle pages")?;
    ensure!(!source.is_empty(), "Empty reference");
    let hybrid_id = &args[4];
    let compare_id = &args[5];
    for id in [hybrid_id, compare_id] {
        ensure!(!id.contains('/') && !id.contains(".."), "Invalid run ID");
    }
    let run = root.join("runs").join(hybrid_id);
    let compare_run = root.join("runs").join(compare_id);
    let state_dir = run.join("checkpoints");
    fs::create_dir_all(&state_dir)?;
    fs::create_dir_all(&compare_run)?;
    let previous_metrics = if run.join("manifest.json").is_file() {
        read(&run.join("manifest.json"))?["metrics"].clone()
    } else {
        Value::Null
    };
    let mut processor: Option<MultiProcessor> = None;
    let mut load_seconds = previous_metrics["model_load_seconds"]
        .as_f64()
        .unwrap_or(0.);
    let start = Instant::now();
    let mut pages = Vec::new();
    let mut compare_pages = Vec::new();

    for (position, p) in source.iter().enumerate() {
        let i = p["index"].as_u64().unwrap_or(position as u64);
        let checkpoint = state_dir.join(format!("page_{i:03}.json"));
        let state = if checkpoint.is_file() {
            read(&checkpoint)?
        } else {
            Value::Null
        };
        if state["routing_version"] == 2 {
            pages.push(state["hybrid"].clone());
            compare_pages.push(state["comparison"].clone());
            continue;
        }
        // A previous routing policy may have cached Nano output for this page.
        // Reuse it for regions that still qualify as pure text.
        let old_nano: HashMap<_, _> =
            state["comparison"]["stages"]["region_comparison"]["metadata"]["region_comparisons"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| {
                    r["source_model"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("OCRia"))
                })
                .filter_map(|r| Some((r["id"].as_u64()? as usize, r)))
                .collect();
        let raw_path = p["stages"]["assembly"]["metadata"]["raw_response_file"]
            .as_str()
            .context("Missing imported raw Paddle response file")?;
        let raw = read(&root.join(raw_path))?;
        let raw_by_id: HashMap<_, _> = raw
            .as_array()
            .context("Missing raw records")?
            .iter()
            .filter_map(|r| {
                r["request_id"]
                    .as_str()?
                    .rsplit(':')
                    .next()?
                    .parse::<usize>()
                    .ok()
                    .map(|id| (id, r))
            })
            .collect();
        let original: Vec<RecognizedRegion> = serde_json::from_value(
            p["stages"]["recognition"]["metadata"]["recognized_regions"].clone(),
        )?;
        let page_regions: Vec<_> = original.iter().map(|r| r.prepared.clone()).collect();
        let mut regions = Vec::with_capacity(original.len());
        let mut model_names = HashMap::new();
        let mut comparisons = Vec::new();
        let mut nano_seconds = 0.;
        let mut reference_text_seconds = 0.;
        let mut reused_seconds = 0.;
        let mut nano_count = 0;
        let mut reused_count = 0;
        let mut nano_empty = 0;
        let mut nano_errors = 0;
        let mut formula_routed = 0;
        for old in original {
            let mut new = old.clone();
            let id = old.prepared.region.id;
            let route = model_route(&old.prepared, &page_regions);
            let formula_text = route == ModelRoute::Paddle
                && model_route(&old.prepared, &[]) == ModelRoute::NanoText;
            let paddle_seconds = raw_by_id
                .get(&id)
                .and_then(|r| r["response"]["server"]["inference_seconds"].as_f64())
                .unwrap_or(old.seconds);
            let mut lines = Value::Null;
            let model = match route {
                ModelRoute::NanoText => {
                    if let Some(cached) = old_nano.get(&id) {
                        new.text = cached["mixed_text"]
                            .as_str()
                            .context("Missing cached text")?
                            .to_owned();
                        new.error = cached["mixed_error"].as_str().map(str::to_owned);
                        new.seconds = cached["mixed_seconds"]
                            .as_f64()
                            .context("Missing cached timing")?;
                        lines = cached["nano_lines"].clone();
                    } else {
                        if processor.is_none() {
                            let load = Instant::now();
                            processor = Some(
                                MultiProcessor::new(Path::new(&args[3]), Path::new(&args[2]), 4)?
                                    .with_region_options(RegionOptions::default()),
                            );
                            load_seconds = load.elapsed().as_secs_f64();
                            eprintln!("Nano loaded in {:.2}s", load_seconds);
                        }
                        let timer = Instant::now();
                        let crop = old.prepared.crop.as_deref().context("Missing crop")?;
                        let image = image::open(root.join(crop))?.into_rgb8();
                        match processor.as_ref().unwrap().recognize_text(&image) {
                            Ok((text, nano_lines)) => {
                                new.text = text;
                                new.error = None;
                                lines = serde_json::to_value(nano_lines)?;
                            }
                            Err(error) => {
                                new.text = String::new();
                                new.error = Some(format!("{error:#}"));
                            }
                        }
                        new.seconds = timer.elapsed().as_secs_f64();
                    }
                    nano_errors += usize::from(new.error.is_some());
                    nano_empty += usize::from(new.error.is_none() && new.text.trim().is_empty());
                    new.completion_tokens = None;
                    new.truncated = false;
                    nano_seconds += new.seconds;
                    reference_text_seconds += paddle_seconds;
                    nano_count += 1;
                    "OCRia-nano 1.5.2"
                }
                ModelRoute::Paddle => {
                    reused_count += 1;
                    reused_seconds += paddle_seconds;
                    // Keep the exact imported text and only change the latency
                    // accounting to the historic model inference measurement.
                    new.seconds = paddle_seconds;
                    if formula_text {
                        formula_routed += 1;
                        "PaddleOCR-VL-1.8 (text with formula; reused)"
                    } else {
                        "PaddleOCR-VL-1.8 (reused)"
                    }
                }
                ModelRoute::Preserve => "Retained image",
                ModelRoute::Skip => "Excluded",
            };
            model_names.insert(id, model);
            if old.prepared.crop.is_some() {
                comparisons.push(json!({
                    "id":id,"label":old.prepared.region.label,"route":old.prepared.route,
                    "crop":old.prepared.crop,"crop_width":old.prepared.crop_width,"crop_height":old.prepared.crop_height,
                    "source_model":model,"formula_routed":formula_text,"paddle_text":old.text,"mixed_text":new.text,
                    "paddle_seconds":paddle_seconds,"mixed_seconds":new.seconds,
                    "paddle_error":old.error,"mixed_error":new.error,
                    "paddle_truncated":old.truncated,"mixed_truncated":new.truncated,
                    "nano_lines":lines,
                }));
            }
            regions.push(new);
        }
        let detection_seconds = p["benchmark"]["cached_layout_seconds"]
            .as_f64()
            .unwrap_or(0.);
        let preparation_seconds = p["benchmark"]["prepare_seconds"].as_f64().unwrap_or(0.);
        let common_seconds = detection_seconds + preparation_seconds;
        let recognized = RecognizedPage {
            regions: regions.clone(),
            seconds: nano_seconds + reused_seconds,
        };
        let assembled = recognized.assemble();
        let assembly_seconds = assembled.seconds;
        let reference_seconds = common_seconds
            + reference_text_seconds
            + reused_seconds
            + p["benchmark"]["assembly_seconds"].as_f64().unwrap_or(0.);
        let hybrid_seconds = common_seconds + nano_seconds + reused_seconds + assembly_seconds;
        let markdown_path = run.join(format!("page_{i:03}.md"));
        fs::write(
            &markdown_path,
            assembled
                .markdown
                .replace("benchmark_inputs/", "../../benchmark_inputs/"),
        )?;
        let image = &p["stages"]["layout"];
        let entry = |seconds, metadata| json!({"image":image["image"],"width":image["width"],"height":image["height"],"seconds":seconds,"metadata":metadata});
        let mut hybrid = p.clone();
        hybrid["elapsed_seconds"] = json!(hybrid_seconds);
        hybrid["stages"]["recognition"] = entry(
            nano_seconds + reused_seconds,
            json!({"recognized_regions":named_regions(&regions,&model_names)?,"backend":"Nano local CPU + reused Paddle T4 outputs","model":"MultiProcessor"}),
        );
        hybrid["stages"]["assembly"] = entry(
            assembly_seconds,
            json!({
                "assembled_blocks":named_regions(&assembled.blocks,&model_names)?,
                "markdown":assembled.markdown,"markdown_file":relative(&root,&markdown_path)?,
            }),
        );
        hybrid["hybrid_metrics"] = json!({
            "nano_seconds":nano_seconds,"reference_text_seconds":reference_text_seconds,
            "reused_paddle_seconds":reused_seconds,"common_seconds":common_seconds,
            "reference_seconds":reference_seconds,"hybrid_seconds":hybrid_seconds,
            "nano_count":nano_count,"paddle_reused":reused_count,"nano_empty":nano_empty,"nano_errors":nano_errors,
            "formula_routed":formula_routed,
            "assembly_seconds":assembly_seconds,
        });
        let comparison = json!({"index":i,"pdf":p["pdf"],"page":p["page"],"elapsed_seconds":hybrid_seconds,
        "hybrid_metrics":hybrid["hybrid_metrics"],
        "stages":{"original":p["stages"]["original"],"region_comparison": entry(0.,json!({
            "region_comparisons":comparisons,"changed_text_regions":nano_count,
            "speedup":reference_seconds/hybrid_seconds.max(1e-9),
        }))}});
        write(
            &checkpoint,
            &json!({"routing_version":2,"hybrid":hybrid,"comparison":comparison}),
        )?;
        pages.push(hybrid);
        compare_pages.push(comparison);
        if (position + 1) % 10 == 0 || position + 1 == source.len() {
            eprintln!(
                "{}/{} pages, {:.1}s elapsed",
                position + 1,
                source.len(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    ensure!(pages.len() == source.len(), "Incomplete run");
    let n = pages.len() as f64;
    let pure = sum(&pages, "reference_seconds");
    let mixed = sum(&pages, "hybrid_seconds");
    let nano = sum(&pages, "nano_seconds");
    let reference_text = sum(&pages, "reference_text_seconds");
    let metrics = json!({
        "pages":pages.len(),"expected_pages":source.len(),
        "elapsed_seconds":mixed,"processing_pages_per_second":n/mixed.max(1e-9),
        "end_to_end_pages_per_second":n/mixed.max(1e-9),
        "reference_pipeline_seconds":pure,"estimated_hybrid_seconds":mixed,
        "speedup_vs_paddle":pure/mixed.max(1e-9),"text_speedup":reference_text/nano.max(1e-9),
        "reference_text_seconds":reference_text,"nano_seconds":nano,
        "reused_paddle_seconds":sum(&pages,"reused_paddle_seconds"),"common_seconds":sum(&pages,"common_seconds"),
        "nano_recognized":sum(&pages,"nano_count"),"paddle_reused":sum(&pages,"paddle_reused"),
        "nano_empty":sum(&pages,"nano_empty"),"nano_errors":sum(&pages,"nano_errors"),"formula_routed":sum(&pages,"formula_routed"),
        "nano_pages_per_second":n/nano.max(1e-9),"nano_peak_rss_mib":rss_mib().max(previous_metrics["nano_peak_rss_mib"].as_f64().unwrap_or(0.)),
        "model_load_seconds":load_seconds,"threads":4,"engine_stats":processor.as_ref().map(MultiProcessor::stats).unwrap_or_else(||previous_metrics["engine_stats"].clone()),
        "stage_pages_per_second":{"recognition":n/(nano+sum(&pages,"reused_paddle_seconds")).max(1e-9)}
    });
    let config = json!({"processor":"multi","routing_version":2,"skip_header":true,"skip_footer":true,"reference_run":reference["id"],"nano_model":"OCRia-nano-1.5.2","paddle_model":"PaddleOCR-VL-1.8"});
    let description = "Local OCRia-nano pure text recognition. Text with detected formulas and other specialized regions use reused Paddle outputs. Speed estimate combines measured CPU Nano time and historical GPU Paddle inference time, with identical cached preprocessing.";
    write(
        &run.join("manifest.json"),
        &json!({"id":hybrid_id,"name":"MultiProcessor · Nano text + Paddle regions","status":"completed","description":description,"configuration":config,"stages":reference["stages"],"pages":pages,"metrics":metrics}),
    )?;
    write(
        &compare_run.join("manifest.json"),
        &json!({"id":compare_id,"name":"Region comparison · Paddle vs MultiProcessor","status":"completed","description":"Compare the identical crop, pure Paddle output, and mixed output. All speed figures use the same historical Paddle and measured Nano recognition timings.","configuration":config,"stages":[{"id":"original","label":"Original"},{"id":"region_comparison","label":"Compare regions"}],"pages":compare_pages,"metrics":metrics}),
    )?;
    eprintln!(
        "Completed {} pages: local Nano {:.2}s, projected hybrid {:.2}s, speedup {:.2}x",
        n,
        nano,
        mixed,
        pure / mixed.max(1e-9)
    );
    Ok(())
}
