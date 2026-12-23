//! GPU comparison using a local or remote OpenAI-compatible API, or a notebook
//! JSONL response file. All runs use a stable, shared set of page inputs.
use anyhow::{Context, Result, ensure};
use iron_processor::document_layout::Region;
use iron_processor::document_regions::{
    PreparedRegion, RecognizedPage, RecognizedRegion, Route, prepare_regions,
    recognition::{ApiRecognitionResponse, ApiRecognizer},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

const PAGE_PROMPT: &str = "Full Page Recognition:";

fn relative(root: &Path, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("Invalid path")?
        .to_owned())
}
fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temporary, path)?;
    Ok(())
}
fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}

fn prepare(root: &Path, layout_manifest: &Path, output: &Path) -> Result<()> {
    let source = read_json(layout_manifest)?;
    let pages = source["pages"].as_array().context("Missing layout pages")?;
    fs::create_dir_all(output)?;
    let mut inputs = Vec::new();
    for (index, page) in pages.iter().enumerate() {
        let layout = &page["stages"]["layout"];
        let regions: Vec<Region> = serde_json::from_value(layout["metadata"]["regions"].clone())?;
        let image =
            image::open(root.join(layout["image"].as_str().context("Missing layout image")?))?
                .into_rgb8();
        let dir = output.join("regions").join(format!("page_{index:03}"));
        fs::create_dir_all(&dir)?;
        let prepared = prepare_regions(&image, &regions, |id, crop| {
            let path = dir.join(format!("region_{id:03}.jpg"));
            let mut encoder = jpeg_encoder::Encoder::new(fs::File::create(&path)?, 95);
            encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_1_1);
            encoder.encode(
                crop.as_raw(),
                crop.width().try_into()?,
                crop.height().try_into()?,
                jpeg_encoder::ColorType::Rgb,
            )?;
            relative(root, &path)
        })?;
        inputs.push(json!({"index":index,"source":page,"prepared_regions":prepared.regions,"prepare_seconds":prepared.seconds}));
        if (index + 1) % 10 == 0 || index + 1 == pages.len() {
            eprintln!("Prepared {}/{} pages", index + 1, pages.len());
        }
    }
    write_json(
        &output.join("manifest.json"),
        &json!({"schema":1,"source_id":source["id"],"stages":source["stages"],"pages":inputs}),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Record {
    model: String,
    mode: String,
    request_id: String,
    seconds: f64,
    response: ApiRecognitionResponse,
    #[serde(default)]
    error: Option<String>,
}
fn read_records(path: &Path, model: &str, mode: &str) -> Result<HashMap<String, Record>> {
    let mut records = HashMap::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let record: Record = serde_json::from_str(&line)?;
        if record.model == model && record.mode == mode {
            records.insert(record.request_id.clone(), record);
        }
    }
    Ok(records)
}

struct Requests {
    api: Option<ApiRecognizer>,
    replay: HashMap<String, Record>,
    model: String,
    mode: String,
    root: PathBuf,
    cache: PathBuf,
}

/// Reduce extreme aspect ratios after a server-side image-processing failure.
/// Padding preserves the original content and the downscale caps input length.
fn retry_image(bytes: &[u8]) -> Result<Vec<u8>> {
    let image = image::load_from_memory(bytes)?
        .thumbnail(1536, 1536)
        .into_rgb8();
    let width = image.width().max(image.height().div_ceil(12)).max(64);
    let height = image.height().max(image.width().div_ceil(12)).max(64);
    let mut canvas = image::RgbImage::from_pixel(width, height, image::Rgb([255; 3]));
    image::imageops::replace(
        &mut canvas,
        &image,
        ((width - image.width()) / 2).into(),
        ((height - image.height()) / 2).into(),
    );
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95).encode_image(&canvas)?;
    Ok(bytes)
}

impl Requests {
    fn call(&self, id: &str, image: &str, prompt: &str, limit: u32) -> Result<Record> {
        if let Some(record) = self.replay.get(id) {
            return Ok(record.clone());
        }
        let api = self
            .api
            .as_ref()
            .context(format!("Missing notebook response for {id}"))?;
        let cache = self.cache.join(format!("{}.json", id.replace(':', "_")));
        if cache.is_file() {
            let record: Record = serde_json::from_reader(fs::File::open(cache)?)?;
            ensure!(
                record.model == self.model && record.mode == self.mode && record.request_id == id,
                "Cached response mismatch"
            );
            return Ok(record);
        }
        let start = Instant::now();
        let bytes = fs::read(self.root.join(image))?;
        let mut error = None;
        let response = match api.recognize_image(prompt, &bytes, limit) {
            Ok(response) => response,
            Err(first) if format!("{first:#}").contains("error: 500") => {
                let original = image::load_from_memory(&bytes)?;
                let ratio = original.width().max(original.height()) as f64
                    / original.width().min(original.height()).max(1) as f64;
                eprintln!("Retrying {id} with a bounded image after HTTP 500");
                match api.recognize_image(prompt, &retry_image(&bytes)?, limit) {
                    Ok(mut response) => {
                        response.server["retry_preprocessing"] = json!("downscaled and padded");
                        response
                    }
                    Err(second) if ratio > 20.0 && format!("{second:#}").contains("error: 500") => {
                        error = Some(
                            "Server rejected this extreme-aspect-ratio crop after a resized retry"
                                .to_owned(),
                        );
                        ApiRecognitionResponse {
                            text: String::new(),
                            completion_tokens: None,
                            truncated: false,
                            raw_text: None,
                            server: json!({"retry_preprocessing":"downscaled and padded"}),
                        }
                    }
                    Err(second) => return Err(second),
                }
            }
            Err(other) => return Err(other),
        };
        let record = Record {
            model: self.model.clone(),
            mode: self.mode.clone(),
            request_id: id.to_owned(),
            seconds: start.elapsed().as_secs_f64(),
            response,
            error,
        };
        write_json(&cache, &record)?;
        Ok(record)
    }
    fn contains(&self, id: &str) -> bool {
        self.api.is_some() || self.replay.contains_key(id)
    }
}

fn model_name(model: &str) -> &str {
    match model {
        "paddleocr-vl-1.8" => "PaddleOCR-VL-1.8 0.9B",
        "ocria-1" => "OCRia-1 4B",
        "lightonocr-3-4b" => "LightOnOCR-3 4B",
        _ => model,
    }
}
fn run(
    root: &Path,
    input_path: &Path,
    run_id: &str,
    model: &str,
    mode: &str,
    backend: &str,
    location: &str,
) -> Result<()> {
    ensure!(
        matches!(mode, "regions" | "page"),
        "Mode must be regions or page"
    );
    ensure!(
        model != "paddleocr-vl-1.8" || mode == "regions",
        "PaddleOCR uses individual regions"
    );
    ensure!(
        !run_id.contains('/') && !run_id.contains(".."),
        "Invalid run ID"
    );
    let input = read_json(input_path)?;
    let pages = input["pages"].as_array().context("Missing inputs")?;
    let run = root.join("runs").join(run_id);
    fs::create_dir_all(run.join("requests"))?;
    let requests = Requests {
        api: if backend == "--api-url" {
            Some(ApiRecognizer::new(
                location,
                model.into(),
                std::env::var("IRON_API_KEY").ok().filter(|s| !s.is_empty()),
            )?)
        } else {
            None
        },
        replay: if backend == "--results" {
            read_records(Path::new(location), model, mode)?
        } else {
            HashMap::new()
        },
        model: model.into(),
        mode: mode.into(),
        root: root.to_path_buf(),
        cache: run.join("requests"),
    };
    ensure!(
        requests.api.is_some() || !requests.replay.is_empty(),
        "No results for {model} {mode}"
    );
    let name = format!(
        "{} · {} (GPU)",
        model_name(model),
        if mode == "regions" {
            "Layout regions"
        } else {
            "Full page"
        }
    );
    let checkpoint = run.join("manifest.json");
    let previous = if checkpoint.is_file() {
        read_json(&checkpoint)?
    } else {
        Value::Null
    };
    if !previous.is_null() {
        ensure!(
            previous["configuration"]["model"] == model
                && previous["configuration"]["mode"] == mode
                && previous["configuration"]["input_source"] == input["source_id"]
                && previous["configuration"]["transport"] == backend,
            "Run ID already used with different settings"
        );
    }
    let mut results = previous["pages"].as_array().cloned().unwrap_or_default();
    let mut stages = if mode == "regions" {
        input["stages"]
            .as_array()
            .context("Missing stages")?
            .clone()
    } else {
        vec![json!({"id":"original","label":"Original"})]
    };
    if mode == "regions" {
        stages.push(json!({"id":"prepared_regions","label":"Prepare regions"}));
    }
    stages.extend([
        json!({"id":"recognition","label":"Region recognition"}),
        json!({"id":"assembly","label":"Assembled page"}),
    ]);
    if mode == "page" {
        stages[1]["label"] = json!("Full-page recognition");
    }
    for page in pages {
        let index = page["index"].as_u64().context("Missing page index")?;
        if results.iter().any(|p| p["index"] == index) {
            continue;
        }
        let source = &page["source"];
        let mut output = source.clone();
        output["index"] = json!(index);
        let original = &source["stages"]["original"];
        let layout = &source["stages"]["layout"];
        let image = if mode == "regions" { layout } else { original };
        let entry = |seconds: f64, metadata: Value| json!({"image":image["image"],"width":image["width"],"height":image["height"],"seconds":seconds,"metadata":metadata});
        let mut records = Vec::new();
        let mut prepared_seconds = 0.;
        let mut cached_layout_seconds = 0.;
        let (markdown, assembly_seconds, excluded, assembly_meta, recognition_meta) = if mode
            == "regions"
        {
            let prepared: Vec<PreparedRegion> =
                serde_json::from_value(page["prepared_regions"].clone())?;
            let ids = prepared
                .iter()
                .filter(|r| r.prompt.is_some())
                .map(|r| format!("{index}:{}", r.region.id));
            if !ids.clone().all(|id| requests.contains(&id)) {
                continue;
            }
            prepared_seconds = page["prepare_seconds"].as_f64().unwrap_or(0.);
            for stage in ["orientation", "blank_border", "layout"] {
                cached_layout_seconds += source["stages"][stage]["seconds"]
                    .as_f64()
                    .unwrap_or_default();
            }
            let mut regions = Vec::new();
            for item in &prepared {
                let mut recognized = RecognizedRegion {
                    prepared: item.clone(),
                    text: String::new(),
                    seconds: 0.,
                    completion_tokens: None,
                    truncated: false,
                    error: None,
                };
                if let Some(prompt) = item.prompt.as_deref() {
                    let id = format!("{index}:{}", item.region.id);
                    let limit = if model == "paddleocr-vl-1.8" {
                        if matches!(item.route, Route::Table | Route::Chart) {
                            2048
                        } else {
                            1024
                        }
                    } else {
                        8192
                    };
                    let record = requests.call(
                        &id,
                        item.crop.as_deref().context("Missing crop")?,
                        prompt,
                        limit,
                    )?;
                    recognized.text = record.response.text.clone();
                    recognized.seconds = (record.seconds
                        - record.response.server["load_seconds"]
                            .as_f64()
                            .unwrap_or_default())
                    .max(0.);
                    recognized.completion_tokens = record.response.completion_tokens;
                    recognized.truncated = record.response.truncated;
                    recognized.error = record.error.clone();
                    records.push(record);
                }
                regions.push(recognized);
            }
            let excluded = prepared.iter().filter(|r| r.route == Route::Skip).count();
            output["stages"]["prepared_regions"] = entry(
                prepared_seconds,
                json!({"prepared_regions":prepared,"excluded_regions":excluded}),
            );
            let recognition_meta =
                json!({"recognized_regions":regions,"model":model,"backend":"GPU API"});
            let recognized = RecognizedPage {
                regions,
                seconds: records.iter().map(|r| r.seconds).sum(),
            };
            let assembled = recognized.assemble();
            (
                assembled.markdown,
                assembled.seconds,
                excluded,
                json!({"assembled_blocks":assembled.blocks}),
                recognition_meta,
            )
        } else {
            let id = format!("{index}:page");
            if !requests.contains(&id) {
                continue;
            }
            output["stages"] = json!({"original":original});
            let record = requests.call(
                &id,
                original["image"]
                    .as_str()
                    .context("Missing original image")?,
                PAGE_PROMPT,
                24576,
            )?;
            let text = record.response.text.clone();
            let meta = json!({"full_page_text":text,"model":model,"backend":"GPU API","truncated":record.response.truncated});
            records.push(record);
            (text.clone(), 0., 0, json!({"full_page_text":text}), meta)
        };
        let recognition_seconds = records.iter().map(|r| r.seconds).sum::<f64>();
        let server_seconds = records
            .iter()
            .filter_map(|r| r.response.server["inference_seconds"].as_f64())
            .sum::<f64>();
        let load_seconds = records
            .iter()
            .filter_map(|r| r.response.server["load_seconds"].as_f64())
            .sum::<f64>();
        let recognition_work = (recognition_seconds - load_seconds).max(0.);
        let startup_seconds = records
            .iter()
            .filter_map(|r| r.response.server["startup_load_seconds"].as_f64())
            .sum::<f64>();
        let raw_response_path = run.join(format!("page_{index:03}_responses.json"));
        let gpu = records
            .iter()
            .find_map(|r| r.response.server["gpu_name"].as_str())
            .unwrap_or("");
        let dtype = records
            .iter()
            .find_map(|r| r.response.server["dtype"].as_str())
            .unwrap_or("");
        let markdown_path = run.join(format!("page_{index:03}.md"));
        // Export relative links to shared crops for Markdown readers.
        let exported = markdown.replace("benchmark_inputs/", "../../benchmark_inputs/");
        fs::write(&markdown_path, exported)?;
        let mut assembly_meta = assembly_meta;
        assembly_meta["markdown"] = json!(markdown);
        assembly_meta["markdown_file"] = json!(relative(root, &markdown_path)?);
        assembly_meta["excluded_regions"] = json!(excluded);
        assembly_meta["raw_response_file"] = json!(relative(root, &raw_response_path)?);
        output["stages"]["recognition"] = entry(recognition_work, recognition_meta);
        output["stages"]["assembly"] = entry(assembly_seconds, assembly_meta);
        output["elapsed_seconds"] = json!(prepared_seconds + recognition_work + assembly_seconds);
        output["benchmark"] = json!({"prepare_seconds":prepared_seconds,"recognition_seconds":recognition_work,
            "server_seconds":server_seconds,"load_seconds":load_seconds+startup_seconds,"assembly_seconds":assembly_seconds,"gpu_name":gpu,"dtype":dtype,
            "cached_layout_seconds":cached_layout_seconds,"excluded":excluded,
            "requests":records.len(),"charts":if mode=="regions"{page["prepared_regions"].as_array().unwrap().iter().filter(|r|r["route"]=="chart").count()}else{0},
            "truncated":records.iter().filter(|r|r.response.truncated).count(),
            "errors":records.iter().filter(|r|r.error.is_some()).count(),
            "gpu_peak_allocated_mib":records.iter().filter_map(|r|r.response.server["gpu_peak_allocated_mib"].as_f64()).fold(0.,f64::max),
            "gpu_peak_reserved_mib":records.iter().filter_map(|r|r.response.server["gpu_peak_reserved_mib"].as_f64()).fold(0.,f64::max),
        });
        write_json(&raw_response_path, &records)?;
        results.push(output);
        results.sort_by_key(|p| p["index"].as_u64().unwrap_or_default());
        let sum = |key: &str| {
            results
                .iter()
                .filter_map(|p| p["benchmark"][key].as_f64())
                .sum::<f64>()
        };
        let max = |key: &str| {
            results
                .iter()
                .filter_map(|p| p["benchmark"][key].as_f64())
                .fold(0., f64::max)
        };
        let n = results.len() as f64;
        let elapsed = sum("prepare_seconds") + sum("recognition_seconds") + sum("assembly_seconds");
        let full = elapsed + sum("cached_layout_seconds");
        let stage_seconds = BTreeMap::from([
            ("prepared_regions", sum("prepare_seconds")),
            ("recognition", sum("recognition_seconds")),
            ("assembly", sum("assembly_seconds")),
        ]);
        let stage_rates: BTreeMap<_, _> = stage_seconds
            .iter()
            .filter(|(_, v)| **v > 0.)
            .map(|(k, v)| (*k, n / v))
            .collect();
        let manifest = json!({"id":run_id,"name":name,"status":if results.len()==pages.len(){"completed"}else{"partial"},"description":format!("{} of {} pages. {}. Cached layout used only in regional mode; model load time excluded from rates.",results.len(),pages.len(),if backend=="--results"{"Notebook batch timings"}else{"API request timings"}),
        "configuration":{"model":model,"mode":mode,"input_source":input["source_id"],"transport":backend},
        "stages":stages,"pages":results,"metrics":{
            "pages":results.len(),"expected_pages":pages.len(),"elapsed_seconds":elapsed,
            "processing_pages_per_second":n/elapsed.max(1e-9),"end_to_end_pages_per_second":n/full.max(1e-9),
            "full_pipeline_seconds":full,"cached_layout_seconds":sum("cached_layout_seconds"),
            "stage_seconds":stage_seconds,"stage_pages_per_second":stage_rates,
            "server_inference_seconds":sum("server_seconds"),"model_load_seconds":sum("load_seconds"),
            "gpu_peak_allocated_mib":max("gpu_peak_allocated_mib"),"gpu_peak_reserved_mib":max("gpu_peak_reserved_mib"),"gpu_name":results.iter().find_map(|p|p["benchmark"]["gpu_name"].as_str().filter(|s|!s.is_empty())),"dtype":results.iter().find_map(|p|p["benchmark"]["dtype"].as_str().filter(|s|!s.is_empty())),
            "recognition_summary":{"recognized":sum("requests")-sum("errors"),"skipped_headers_footers_numbers":sum("excluded"),"charts_recognized":if mode=="regions"{Some(sum("charts"))}else{None},"errors":sum("errors"),"truncated":sum("truncated")},
        }});
        write_json(&checkpoint, &manifest)?;
        eprintln!(
            "{model} {mode}: {}/{} pages ({:.3} pages/s)",
            results.len(),
            pages.len(),
            n / full.max(1e-9)
        );
    }
    ensure!(
        results.len() == pages.len(),
        "Run has {}/{} complete pages; resume with the missing responses",
        results.len(),
        pages.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("prepare") if args.len() == 4 => {
            let root = PathBuf::from(&args[1]).canonicalize()?;
            let output = root.join(&args[3]);
            prepare(&root, Path::new(&args[2]), &output)
        }
        Some("run") if args.len() == 8 && matches!(args[6].as_str(), "--api-url" | "--results") => {
            let root = PathBuf::from(&args[1]).canonicalize()?;
            run(
                &root,
                Path::new(&args[2]),
                &args[3],
                &args[4],
                &args[5],
                &args[6],
                &args[7],
            )
        }
        _ => anyhow::bail!(
            "Usage: iron_api_benchmark prepare VIEWER_ROOT LAYOUT_MANIFEST INPUT_SUBDIR\n       iron_api_benchmark run VIEWER_ROOT INPUT_MANIFEST RUN_ID MODEL regions|page --api-url URL|--results JSONL"
        ),
    }
}
