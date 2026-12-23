//! Resumable local document processor. Produces staged viewer manifests and
//! portable Markdown documents with image/chart assets.
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use iron_processor::{
    AdaptiveBorder, ImageCollection, LayoutDetector, LayoutOptions, OrientationCorrector,
    PageSource,
    backend::DevicePreference,
    document_regions::{
        PreparedRegion, RecognizedPage, RecognizedRegion, RegionOptions, Route,
        recognition::LocalRecognizer,
    },
    postprocessing::{DocumentBlock, DocumentPostProcessor, PageInput},
    processors::{ModelRoute, MultiProcessor, model_route},
};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct PagePlan {
    document: String,
    page: usize,
    file: PathBuf,
    pdf_page: Option<usize>,
    length: u64,
    modified: u64,
}
#[derive(Clone)]
struct Config {
    input: PathBuf,
    root: PathBuf,
    id: String,
    models: PathBuf,
    runtime: PathBuf,
    engine: PathBuf,
    classifiers: PathBuf,
    dpi: u32,
    threads: usize,
    options: RegionOptions,
    port: u16,
}
impl Config {
    fn parse() -> Result<Self> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        ensure!(
            args.len() >= 7,
            "Usage: iron_parse INPUT_DIR OUTPUT_ROOT RUN_ID MODELS_DIR ORT_LIBRARY LLAMA_SERVER POSTPROCESS_MODELS [--dpi N] [--threads N] [--port N] [--skip-header] [--skip-footer]"
        );
        let id = args[2].clone();
        ensure!(
            !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
            "Invalid run ID"
        );
        fs::create_dir_all(&args[1])?;
        let mut config = Self {
            input: PathBuf::from(&args[0]).canonicalize()?,
            root: PathBuf::from(&args[1]).canonicalize()?,
            id,
            models: PathBuf::from(&args[3]).canonicalize()?,
            runtime: PathBuf::from(&args[4]).canonicalize()?,
            engine: PathBuf::from(&args[5]).canonicalize()?,
            classifiers: PathBuf::from(&args[6]).canonicalize()?,
            dpi: 200,
            threads: 4,
            options: RegionOptions {
                skip_header: false,
                skip_footer: false,
            },
            port: 8119,
        };
        let mut flags = args[7..].iter();
        while let Some(flag) = flags.next() {
            match flag.as_str() {
                "--dpi" => config.dpi = flags.next().context("Missing DPI")?.parse()?,
                "--threads" => {
                    config.threads = flags.next().context("Missing thread count")?.parse()?
                }
                "--port" => config.port = flags.next().context("Missing port")?.parse()?,
                "--skip-header" => config.options.skip_header = true,
                "--skip-footer" => config.options.skip_footer = true,
                _ => anyhow::bail!("Unknown option {flag}"),
            }
        }
        ensure!(
            (72..=400).contains(&config.dpi) && config.threads > 0 && config.port > 0,
            "Invalid settings"
        );
        Ok(config)
    }
    fn run(&self) -> PathBuf {
        self.root.join("runs").join(&self.id)
    }
    fn model(&self, family: &str, file: &str) -> PathBuf {
        self.models.join(family).join(file)
    }
    fn path(&self, p: &Path) -> Result<String> {
        Ok(p.strip_prefix(&self.root)?
            .to_str()
            .context("Non UTF-8 path")?
            .to_owned())
    }
    fn settings(&self) -> Value {
        json!({"dpi":self.dpi,"threads":self.threads,"skip_header":self.options.skip_header,"skip_footer":self.options.skip_footer,
            "models":self.models,"runtime":self.runtime,"paddle_engine":self.engine,"postprocess_models":self.classifiers})
    }
}
fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}
fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}
fn collect_files(root: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_dir() {
            collect_files(&entry.path(), files)?;
        } else if ty.is_file() {
            files.push(entry.path());
        }
    }
    Ok(())
}
fn extension(file: &Path) -> String {
    file.extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}
fn page_count(file: &Path) -> Result<usize> {
    let out = Command::new("pdfinfo").arg(file).output()?;
    ensure!(
        out.status.success(),
        "pdfinfo failed for {}: {}",
        file.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("Pages:"))
        .context("Missing PDF page count")?
        .trim()
        .parse()
        .context("Invalid PDF page count")
}
fn discover(config: &Config) -> Result<Vec<PagePlan>> {
    let mut files = Vec::new();
    collect_files(&config.input, &mut files)?;
    files.sort();
    let mut docs: BTreeMap<String, Vec<(PathBuf, Option<usize>)>> = BTreeMap::new();
    for file in files {
        let relative = file.strip_prefix(&config.input)?;
        match extension(&file).as_str() {
            "pdf" => {
                let name = relative.to_string_lossy().into_owned();
                let count = page_count(&file)?;
                ensure!(count > 0, "Empty PDF");
                docs.insert(name, (1..=count).map(|n| (file.clone(), Some(n))).collect());
            }
            "jpeg" | "jpg" | "png" => {
                let name = relative
                    .parent()
                    .unwrap_or(Path::new(""))
                    .join("images")
                    .to_string_lossy()
                    .into_owned();
                docs.entry(name).or_default().push((file, None));
            }
            _ => {}
        }
    }
    let mut pages = Vec::new();
    for (doc, files) in docs {
        for (index, (file, source_page)) in files.into_iter().enumerate() {
            let meta = fs::metadata(&file)?;
            pages.push(PagePlan {
                document: doc.clone(),
                page: index + 1,
                file,
                length: meta.len(),
                modified: meta
                    .modified()?
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_secs(),
                pdf_page: source_page,
            });
        }
    }
    ensure!(!pages.is_empty(), "No supported PDF or image files");
    Ok(pages)
}
fn save_image(path: &Path, image: &RgbImage, quality: u8) -> Result<()> {
    fs::create_dir_all(path.parent().context("Missing image directory")?)?;
    let mut enc = Encoder::new(fs::File::create(path)?, quality);
    enc.set_sampling_factor(SamplingFactor::F_1_1);
    enc.encode(
        image.as_raw(),
        image.width().try_into()?,
        image.height().try_into()?,
        ColorType::Rgb,
    )?;
    Ok(())
}
fn render_source(config: &Config, plan: &PagePlan, dst: &Path) -> Result<()> {
    if dst.is_file() {
        return Ok(());
    }
    fs::create_dir_all(dst.parent().unwrap())?;
    let temporary = dst.with_file_name("original.rendering.jpg");
    if let Some(page) = plan.pdf_page {
        let prefix = temporary.with_extension("");
        let status = Command::new("pdftoppm")
            .args([
                "-r",
                &config.dpi.to_string(),
                "-f",
                &page.to_string(),
                "-l",
                &page.to_string(),
                "-singlefile",
                "-jpeg",
                "-jpegopt",
                "quality=92",
            ])
            .arg(&plan.file)
            .arg(&prefix)
            .output()?;
        ensure!(
            status.status.success() && temporary.is_file(),
            "PDF rendering failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );
    } else {
        save_image(&temporary, &image::open(&plan.file)?.into_rgb8(), 94)?;
    }
    fs::rename(temporary, dst)?;
    Ok(())
}
fn entry(path: String, w: u32, h: u32, seconds: f64, metadata: Value) -> Value {
    json!({"image":path,"width":w,"height":h,"seconds":seconds,"metadata":metadata})
}
fn rss_of(pid: u32) -> f64 {
    fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
        })
        .unwrap_or(0.)
        / 1024.
}
struct Viewer {
    config: Config,
    plan: Vec<PagePlan>,
    pages: Vec<Option<Value>>,
    documents: Vec<Value>,
    server_rss: f64,
}
impl Viewer {
    fn open(config: Config, plan: Vec<PagePlan>) -> Result<Self> {
        let run = config.run();
        fs::create_dir_all(run.join("checkpoints"))?;
        let plan_path = run.join("plan.json");
        let expected = json!({"settings":config.settings(),"pages":plan});
        if plan_path.is_file() {
            ensure!(
                read_json(&plan_path)? == expected,
                "Existing run uses different sources/settings; choose a new run ID."
            );
        } else {
            write_json(&plan_path, &expected)?;
        }
        let mut pages = Vec::new();
        for i in 0..plan.len() {
            let p = run.join("checkpoints").join(format!("page_{i:04}.json"));
            pages.push(if p.exists() {
                Some(read_json(&p)?)
            } else {
                None
            });
        }
        let old = run.join("manifest.json");
        let old = if old.exists() {
            read_json(&old)?
        } else {
            Value::Null
        };
        let documents = old["documents"].as_array().cloned().unwrap_or_default();
        let server_rss = old["metrics"]["recognition_server_peak_rss_mib"]
            .as_f64()
            .unwrap_or(0.);
        Ok(Self {
            config,
            plan,
            pages,
            documents,
            server_rss,
        })
    }
    fn store(&mut self, i: usize, page: Value) -> Result<()> {
        write_json(
            &self
                .config
                .run()
                .join("checkpoints")
                .join(format!("page_{i:04}.json")),
            &page,
        )?;
        self.pages[i] = Some(page);
        self.publish()
    }
    fn publish(&self) -> Result<()> {
        let available: Vec<&Value> = self.pages.iter().flatten().collect();
        if available.is_empty() {
            return Ok(());
        }
        let (mut stage_seconds, mut stage_counts) = (
            BTreeMap::<String, f64>::new(),
            BTreeMap::<String, usize>::new(),
        );
        let (mut recognized, mut errors, mut charts, mut nano, mut paddle, mut truncated) =
            (0, 0, 0, 0, 0, 0);
        let mut recognized_pages = 0;
        let mut reconstructed_pages = 0;
        for p in &available {
            for (key, value) in p["stages"].as_object().context("Missing stages")? {
                *stage_seconds.entry(key.clone()).or_default() +=
                    value["seconds"].as_f64().unwrap_or(0.);
                *stage_counts.entry(key.clone()).or_default() += 1;
            }
            if let Some(regions) =
                p["stages"]["recognition"]["metadata"]["recognized_regions"].as_array()
            {
                recognized_pages += 1;
                for r in regions {
                    if r["error"].is_string() {
                        errors += 1;
                    } else if r["prompt"].is_string() {
                        recognized += 1;
                    }
                    if r["route"] == "chart" && !r["error"].is_string() {
                        charts += 1;
                    }
                    if r["source_model"] == "OCRia-nano-1.5.2" {
                        nano += 1;
                    }
                    if r["source_model"] == "PaddleOCR-VL-1.8" {
                        paddle += 1;
                    }
                    if r["truncated"] == true {
                        truncated += 1;
                    }
                }
            }
            if p["stages"]["reconstruction"].is_object() {
                reconstructed_pages += 1;
            }
        }
        let stages = [
            ("original", "Original"),
            ("orientation", "Orientation"),
            ("blank_border", "Adaptive border"),
            ("layout", "PP-DocLayoutV4"),
            ("prepared_regions", "Prepared regions"),
            ("recognition", "Hybrid OCR"),
            ("assembly", "Page assembly"),
            ("reconstruction", "Document reconstruction"),
        ];
        let rates: BTreeMap<_, _> = stage_seconds
            .iter()
            .filter_map(|(k, v)| (*v > 0.).then_some((k.clone(), stage_counts[k] as f64 / v)))
            .collect();
        let total = stage_seconds.values().sum::<f64>();
        let complete = reconstructed_pages == self.plan.len() && errors == 0;
        let status = if complete { "completed" } else { "partial" };
        let page_count = available.len();
        let manifest = json!({"id":self.config.id,"name":format!("{} · Iron local hybrid",self.config.id),"status":status,
            "description":format!("{} of {} pages reconstructed locally · {} recognized · headers and footers {} · trained Paddle reconstruction",reconstructed_pages,self.plan.len(),recognized_pages,if self.config.options.skip_header||self.config.options.skip_footer{"configured"}else{"retained"}),
            "configuration":{"processor":"iron-local","settings":self.config.settings()},
            "stages":stages.iter().map(|(id,label)|json!({"id":id,"label":label})).collect::<Vec<_>>(),"pages":available,"documents":self.documents,
            "metrics":{"pages":recognized_pages,"expected_pages":self.plan.len(),"prepared_pages":page_count,"reconstructed_pages":reconstructed_pages,
                "elapsed_seconds":total,"processing_pages_per_second":if total>0.{recognized_pages as f64/total}else{0.},"end_to_end_pages_per_second":if total>0.{recognized_pages as f64/total}else{0.},
                "peak_rss_mib":rss_of(std::process::id())+self.server_rss,"recognition_server_peak_rss_mib":self.server_rss,"cpu_threads":self.config.threads,
                "stage_seconds":stage_seconds,"stage_pages_per_second":rates,"recognition_summary":{"recognized":recognized,"errors":errors,"charts_recognized":charts,"nano":nano,"paddle":paddle,"truncated":truncated,"skipped_headers_footers_numbers":0}}});
        write_json(&self.config.run().join("manifest.json"), &manifest)?;
        // Register locally while the job is still running.
        let index = self.config.root.join("tests.json");
        let mut registry = if index.exists() {
            read_json(&index)?
        } else {
            json!({"schema_version":1,"tests":[]})
        };
        let tests = registry["tests"]
            .as_array_mut()
            .context("Invalid viewer index")?;
        let item = json!({"id":self.config.id,"name":manifest["name"],"status":status,"manifest":format!("runs/{}/manifest.json",self.config.id)});
        if let Some(old) = tests.iter_mut().find(|t| t["id"] == self.config.id) {
            if *old != item {
                *old = item;
                write_json(&index, &registry)?;
            }
        } else {
            tests.push(item);
            write_json(&index, &registry)?;
        }
        Ok(())
    }
}

fn prepare_all(viewer: &mut Viewer) -> Result<()> {
    let cfg = viewer.config.clone();
    let pending: Vec<_> = (0..viewer.plan.len())
        .filter(|&i| {
            viewer.pages[i]
                .as_ref()
                .is_none_or(|p| !p["stages"]["prepared_regions"].is_object())
        })
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    let preference = if std::env::var("IRON_DEVICE").as_deref() == Ok("cpu") {
        DevicePreference::Cpu
    } else {
        DevicePreference::Auto
    };
    let mut orientation = OrientationCorrector::with_preference(
        &cfg.runtime,
        &cfg.model("PP-LCNet_x1_0_doc_ori_onnx", "inference.onnx"),
        cfg.threads,
        preference,
    )?;
    let mut layout = LayoutDetector::with_preference(
        &cfg.runtime,
        &cfg.model("PP-DocLayoutV4_onnx", "inference.onnx"),
        cfg.threads,
        preference,
    )?;
    let mut border = AdaptiveBorder::default();
    border.remove_footer = cfg.options.skip_footer;
    for i in pending {
        let plan = &viewer.plan[i];
        let dir = cfg.run().join("page_images").join(format!("page_{i:04}"));
        let original = dir.join("original.jpg");
        render_source(&cfg, plan, &original)?;
        let crops = cfg.run().join("regions").join(format!("page_{i:04}"));
        fs::create_dir_all(&crops)?;
        let source = PageSource {
            pdf: plan.document.clone(),
            page: plan.page,
            image: original.clone(),
        };
        let mut page = json!({"pdf":plan.document,"page":plan.page,"source_file":plan.file.strip_prefix(&cfg.input)?,"elapsed_seconds":0.,"stages":{}});
        let mut current = original.clone();
        let pipeline = ImageCollection::new(vec![source])
            .with_device_preference(preference)
            .correct_orientation()
            .remove_border(border)
            .detect_layout(LayoutOptions::default());
        pipeline.run_with_layout(
            &mut orientation,
            Some(&mut layout),
            |_, s| {
                let width = s.image.width();
                let height = s.image.height();
                if s.name != "original" && s.metadata["changed"].as_bool().unwrap_or(true) {
                    current = dir.join(format!("{}.jpg", s.name));
                    save_image(&current, s.image, 92)?;
                }
                page["stages"][s.name] = entry(
                    cfg.path(&current)?,
                    width,
                    height,
                    s.seconds,
                    s.metadata.clone(),
                );
                if s.name == "layout" {
                    let prepared = s.prepare_regions_with_options(cfg.options, |id, img| {
                        let target = crops.join(format!("region_{id:03}.jpg"));
                        save_image(&target, img, 94)?;
                        cfg.path(&target)
                    })?;
                    let count = prepared.regions.len();
                    page["stages"]["prepared_regions"] = entry(
                        cfg.path(&current)?,
                        width,
                        height,
                        prepared.seconds,
                        json!({"prepared_regions":prepared.regions,"crop_count":count}),
                    );
                }
                Ok(())
            },
            |_, _| Ok(()),
        )?;
        page["elapsed_seconds"] = json!(
            page["stages"]
                .as_object()
                .unwrap()
                .values()
                .map(|v| v["seconds"].as_f64().unwrap_or(0.))
                .sum::<f64>()
        );
        viewer.store(i, page)?;
        if (i + 1) % 10 == 0 || i + 1 == viewer.plan.len() {
            eprintln!("Prepared {}/{} pages", i + 1, viewer.plan.len());
        }
    }
    Ok(())
}
struct Server {
    child: Child,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(cfg: &Config) -> Result<Self> {
        let model = cfg.model("PaddleOCR-VL-1.8-GGUF", "PaddleOCR-VL-1.8-GGUF.gguf");
        let projector = cfg.model("PaddleOCR-VL-1.8-GGUF", "PaddleOCR-VL-1.8-GGUF-mmproj.gguf");
        ensure!(
            model.is_file() && projector.is_file(),
            "Missing Paddle GGUF or projector"
        );
        let log = fs::File::create(cfg.run().join("paddle-server.log"))?;
        let gpu = std::env::var("IRON_GPU_LAYERS").unwrap_or_else(|_| "0".into());
        let mut cmd = Command::new(&cfg.engine);
        cmd.arg("--model")
            .arg(&model)
            .arg("--mmproj")
            .arg(&projector)
            .args([
                "--alias",
                "PaddleOCR-VL-1.8",
                "--jinja",
                "-ngl",
                &gpu,
                "-t",
                &cfg.threads.to_string(),
                "-tb",
                &cfg.threads.to_string(),
                "-c",
                "8192",
                "--parallel",
                "1",
                "--host",
                "127.0.0.1",
                "--port",
                &cfg.port.to_string(),
            ]);
        if gpu == "0" {
            cmd.arg("--no-mmproj-offload");
        }
        let mut server = Self {
            child: cmd
                .stdout(Stdio::from(log.try_clone()?))
                .stderr(Stdio::from(log))
                .spawn()?,
        };
        let url = format!("http://127.0.0.1:{}/health", cfg.port);
        for _ in 0..90 {
            if let Some(status) = server.child.try_wait()? {
                anyhow::bail!("Paddle server exited {status}; see paddle-server.log");
            }
            if Command::new("curl")
                .args([
                    "--silent",
                    "--fail",
                    "--noproxy",
                    "*",
                    "--max-time",
                    "2",
                    &url,
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()?
                .success()
            {
                return Ok(server);
            }
            thread::sleep(Duration::from_secs(2));
        }
        anyhow::bail!("Paddle server did not become ready; see paddle-server.log")
    }
}

fn recognize_one(
    cfg: &Config,
    processor: &MultiProcessor,
    paddle: &mut LocalRecognizer,
    regions: &[PreparedRegion],
    region: &PreparedRegion,
    checkpoint: &Path,
) -> Result<(RecognizedRegion, ModelRoute)> {
    let route = model_route(region, regions);
    if checkpoint.is_file() {
        let cached: RecognizedRegion = serde_json::from_reader(fs::File::open(checkpoint)?)?;
        if cached.error.is_none() {
            return Ok((cached, route));
        }
    }
    let start = Instant::now();
    let mut r = RecognizedRegion {
        prepared: region.clone(),
        text: String::new(),
        seconds: 0.,
        completion_tokens: None,
        truncated: false,
        error: None,
    };
    if matches!(route, ModelRoute::NanoText | ModelRoute::Paddle) {
        let data = fs::read(
            cfg.root
                .join(region.crop.as_deref().context("Missing crop path")?),
        )?;
        let response = processor.recognize_region(region, regions, &data, paddle);
        match response {
            Ok(Some(v)) => {
                r.text = v.text;
                r.completion_tokens = v.completion_tokens;
                r.truncated = v.truncated;
            }
            Ok(None) => {}
            Err(e) => r.error = Some(format!("{e:#}")),
        }
    }
    r.seconds = start.elapsed().as_secs_f64();
    write_json(checkpoint, &r)?;
    Ok((r, route))
}
fn recognize_page(
    viewer: &mut Viewer,
    i: usize,
    processor: &MultiProcessor,
    paddle: &mut LocalRecognizer,
    server: &Server,
) -> Result<()> {
    let cfg = viewer.config.clone();
    let mut p = viewer.pages[i].clone().context("Missing prepared page")?;
    if p["stages"]["recognition"]["metadata"]["recognized_regions"]
        .as_array()
        .is_some_and(|v| v.iter().all(|r| r["error"].is_null()))
    {
        return Ok(());
    }
    let regions: Vec<PreparedRegion> = serde_json::from_value(
        p["stages"]["prepared_regions"]["metadata"]["prepared_regions"].clone(),
    )?;
    let crops = cfg.run().join("regions").join(format!("page_{i:04}"));
    let mut result = Vec::new();
    let mut values = Vec::new();
    let mut seconds = 0.;
    eprintln!(
        "Recognizing page {}/{}: {} p{} ({} regions)",
        i + 1,
        viewer.plan.len(),
        p["pdf"],
        p["page"],
        regions.len()
    );
    for region in &regions {
        let checkpoint = crops.join(format!("region_{:03}.json", region.region.id));
        let (r, route) = recognize_one(&cfg, processor, paddle, &regions, region, &checkpoint)?;
        let source = match route {
            ModelRoute::NanoText => "OCRia-nano-1.5.2",
            ModelRoute::Paddle => "PaddleOCR-VL-1.8",
            ModelRoute::Preserve => "Source image",
            ModelRoute::Skip => "Excluded",
        };
        if route == ModelRoute::Paddle {
            eprintln!(
                "  Paddle region {} ({}) {:.2}s{}",
                region.region.id,
                region.region.label,
                r.seconds,
                if r.error.is_some() { " ERROR" } else { "" }
            );
        }
        let mut v = serde_json::to_value(&r)?;
        v["source_model"] = json!(source);
        values.push(v);
        seconds += r.seconds;
        result.push(r);
    }
    let layout = &p["stages"]["layout"];
    let w = layout["width"].as_u64().unwrap() as u32;
    let h = layout["height"].as_u64().unwrap() as u32;
    let image = layout["image"].as_str().unwrap().to_owned();
    p["stages"]["recognition"] = entry(
        image.clone(),
        w,
        h,
        seconds,
        json!({"recognized_regions":values,"backend":"Local Rust OCRia + llama.cpp Paddle","model":"MultiProcessor"}),
    );
    let assembled = RecognizedPage {
        regions: result,
        seconds,
    }
    .assemble();
    let md_dir = cfg.run().join("page_markdown");
    fs::create_dir_all(&md_dir)?;
    let md_path = md_dir.join(format!("page_{i:04}.md"));
    // Page-level Markdown uses viewer-root links; make them relative to its on-disk location.
    fs::write(
        &md_path,
        assembled
            .markdown
            .replace(&format!("runs/{}/", cfg.id), "../"),
    )?;
    p["stages"]["assembly"] = entry(
        image,
        w,
        h,
        assembled.seconds,
        json!({"assembled_blocks":assembled.blocks,"markdown":assembled.markdown,"markdown_file":cfg.path(&md_path)?}),
    );
    p["elapsed_seconds"] = json!(
        p["stages"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v["seconds"].as_f64().unwrap_or(0.))
            .sum::<f64>()
    );
    viewer.server_rss = viewer.server_rss.max(rss_of(server.child.id()));
    viewer.store(i, p)
}
fn portable_assets(block: &mut DocumentBlock, destination: &Path, cfg: &Config) -> Result<()> {
    if matches!(block.route, Route::Image | Route::Chart) || block.error.is_some() {
        if let Some(path) = &block.crop {
            let source = &block.sources[0];
            let name = format!("page_{:03}_region_{:03}.jpg", source.page, source.id);
            let target = destination.join("assets").join(&name);
            fs::create_dir_all(target.parent().unwrap())?;
            fs::copy(cfg.root.join(path), &target)?;
            block.crop = Some(format!("assets/{name}"));
        }
    }
    for child in &mut block.related {
        portable_assets(child, destination, cfg)?;
    }
    Ok(())
}
fn reconstruct_doc(
    viewer: &mut Viewer,
    indexes: &[usize],
    post: &DocumentPostProcessor,
) -> Result<()> {
    let cfg = viewer.config.clone();
    let name = viewer.plan[indexes[0]].document.clone();
    let pages = indexes
        .iter()
        .map(|&i| {
            let p = viewer.pages[i].as_ref().context("Missing page")?;
            let l = &p["stages"]["layout"];
            let a = &p["stages"]["assembly"]["metadata"]["assembled_blocks"];
            Ok(PageInput {
                page: viewer.plan[i].page,
                width: l["width"].as_u64().unwrap() as u32,
                height: l["height"].as_u64().unwrap() as u32,
                regions: serde_json::from_value(a.clone())?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let timer = Instant::now();
    let doc = post.reconstruct(pages, |crop| {
        Ok(image::open(cfg.root.join(crop))?.into_rgb8())
    })?;
    let elapsed = timer.elapsed().as_secs_f64();
    let mut sub = PathBuf::from(&name);
    if extension(&sub) == "pdf" {
        sub.set_extension("");
    }
    let destination = cfg.run().join("documents").join(sub);
    fs::create_dir_all(&destination)?;
    let doc_json = destination.join("document.json");
    write_json(&doc_json, &doc)?;
    let mut markdown = format!("# {}\n\n", name);
    for (page, &i) in doc.pages.iter().zip(indexes) {
        let mut exported = page.blocks.clone();
        for b in &mut exported {
            portable_assets(b, &destination, &cfg)?;
        }
        markdown.push_str(&format!("<!-- Source page {} -->\n\n", page.page));
        let page_md = exported
            .iter()
            .map(|b| b.markdown(""))
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        markdown.push_str(&page_md);
        markdown.push_str("\n\n");
        let page_dir = destination.join("pages");
        fs::create_dir_all(&page_dir)?;
        let page_file = page_dir.join(format!("page_{:03}.md", page.page));
        fs::write(&page_file, page_md.replace("](assets/", "](../assets/"))?;
        let mut p = viewer.pages[i].clone().unwrap();
        let layout = &p["stages"]["layout"];
        let changes = doc
            .events
            .iter()
            .filter(|event| event.sources.iter().any(|s| s.page == page.page))
            .collect::<Vec<_>>();
        let decisions = doc
            .classifier_decisions
            .iter()
            .filter(|d| d.sources.iter().any(|s| s.page == page.page))
            .collect::<Vec<_>>();
        p["stages"]["reconstruction"] = entry(
            layout["image"].as_str().unwrap().to_owned(),
            layout["width"].as_u64().unwrap() as u32,
            layout["height"].as_u64().unwrap() as u32,
            elapsed / doc.pages.len() as f64,
            json!({"assembled_blocks":page.viewer_blocks(),"markdown_file":cfg.path(&page_file)?,"document_markdown_file":cfg.path(&destination.join("document.md"))?,"document_json_file":cfg.path(&doc_json)?,"reconstruction_events":changes,"classifier_decisions":decisions}),
        );
        // Save document only after all portable assets and Markdown are available.
        write_json(
            &cfg.run()
                .join("checkpoints")
                .join(format!("page_{i:04}.json")),
            &p,
        )?;
        viewer.pages[i] = Some(p);
    }
    fs::write(destination.join("document.md"), markdown)?;
    viewer.documents.retain(|d| d["pdf"] != name);
    viewer.documents.push(json!({"pdf":name,"pages":indexes.len(),"markdown_file":cfg.path(&destination.join("document.md"))?,"json_file":cfg.path(&doc_json)?}));
    viewer.publish()?;
    eprintln!("Exported document: {name}");
    Ok(())
}
fn main() -> Result<()> {
    let cfg = Config::parse()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build_global()?;
    let plan = discover(&cfg)?;
    let docs = plan
        .iter()
        .map(|p| p.document.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    eprintln!(
        "{} pages in {} documents. Output: {}",
        plan.len(),
        docs,
        cfg.run().display()
    );
    let mut viewer = Viewer::open(cfg.clone(), plan)?;
    viewer.publish()?;
    prepare_all(&mut viewer)?;
    eprintln!("All pages prepared. Loading local recognition models.");
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    let mut order = Vec::new();
    for (i, p) in viewer.plan.iter().enumerate() {
        if !groups.contains_key(&p.document) {
            order.push(p.document.clone());
        }
        groups.entry(p.document.clone()).or_default().push(i);
    }
    let post = DocumentPostProcessor::with_classifiers(&cfg.classifiers)?;
    let processor = MultiProcessor::new(
        &cfg.models.join("OCRia-nano-1.5.2"),
        &cfg.runtime,
        cfg.threads,
    )?
    .with_region_options(cfg.options);
    let server = Server::start(&cfg)?;
    let mut paddle = LocalRecognizer {
        port: cfg.port,
        model: "PaddleOCR-VL-1.8".into(),
    };
    for name in order {
        let indexes = &groups[&name];
        for &i in indexes {
            recognize_page(&mut viewer, i, &processor, &mut paddle, &server)?;
        }
        reconstruct_doc(&mut viewer, indexes, &post)?;
    }
    eprintln!(
        "Finished all documents. See {}/documents",
        cfg.run().display()
    );
    Ok(())
}
