use anyhow::{Context, Result, ensure};
use iron_processor::{
    AdaptiveBorder, ImageCollection, LayoutDetector, LayoutOptions, OrientationCorrector,
    PageSource, StageResult, backend::DevicePreference,
};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use serde_json::{Map, Value, json};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    time::Instant,
};

fn process_usage() -> Result<(f64, f64)> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied structure on success.
    let code = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    ensure!(code == 0, "getrusage failed");
    let usage = unsafe { usage.assume_init() };
    let seconds = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 / 1_000_000.0;
    Ok((
        seconds(usage.ru_utime) + seconds(usage.ru_stime),
        usage.ru_maxrss as f64 / 1024.0,
    ))
}

fn current_rss() -> Result<f64> {
    let status = fs::read_to_string("/proc/self/status")?;
    let line = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .context("VmRSS missing")?;
    Ok(line
        .split_whitespace()
        .nth(1)
        .context("VmRSS value missing")?
        .parse::<f64>()?
        / 1024.0)
}

fn relative(root: &Path, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("Non-UTF8 path")?
        .replace('\\', "/"))
}

struct Accumulator {
    stages: Map<String, Value>,
    current_path: PathBuf,
    totals: BTreeMap<String, f64>,
    pages: Vec<Value>,
    cropped: usize,
    footers: usize,
    areas: Vec<f64>,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            stages: Map::new(),
            current_path: PathBuf::new(),
            totals: BTreeMap::new(),
            pages: Vec::new(),
            cropped: 0,
            footers: 0,
            areas: Vec::new(),
        }
    }
    fn stage(
        &mut self,
        root: &Path,
        run: &Path,
        page: &PageSource,
        result: StageResult<'_>,
    ) -> Result<()> {
        if result.name == "original" {
            self.current_path = page.image.clone();
        } else {
            *self.totals.entry(result.name.to_string()).or_default() += result.seconds;
            if result.metadata["changed"].as_bool().unwrap_or(true) {
                let filename = page
                    .image
                    .file_name()
                    .context("Page image filename missing")?;
                let destination = run.join(result.name).join(filename);
                fs::create_dir_all(destination.parent().unwrap())?;
                let writer = BufWriter::new(fs::File::create(&destination)?);
                let mut encoder = Encoder::new(writer, 92);
                encoder.set_sampling_factor(SamplingFactor::F_2_2);
                encoder.encode(
                    result.image.as_raw(),
                    result.image.width().try_into()?,
                    result.image.height().try_into()?,
                    ColorType::Rgb,
                )?;
                self.current_path = destination;
            }
        }
        if result.name == "blank_border" {
            self.cropped += usize::from(result.metadata["changed"].as_bool().unwrap_or(false));
            self.footers +=
                usize::from(result.metadata["footer_removed"].as_bool().unwrap_or(false));
            self.areas.push(
                result.metadata["area_removed_percent"]
                    .as_f64()
                    .unwrap_or(0.0),
            );
        }
        self.stages.insert(result.name.to_string(),json!({
            "image":relative(root,&self.current_path)?,"width":result.image.width(),"height":result.image.height(),
            "seconds":result.seconds,"metadata":result.metadata
        }));
        Ok(())
    }
    fn finish_page(&mut self, page: &PageSource, seconds: f64) {
        self.pages.push(
            json!({"pdf":page.pdf,"page":page.page,"elapsed_seconds":seconds,
            "stages":std::mem::take(&mut self.stages)}),
        );
        if self.pages.len() % 20 == 0 {
            eprintln!("{} pages processed", self.pages.len());
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 5 || args.len() == 6,
        "Usage: iron-processor VIEWER_ROOT SOURCE_MANIFEST ORT_LIBRARY ORIENTATION_MODEL RUN_ID [LAYOUT_MODEL]"
    );
    let root = PathBuf::from(&args[0]).canonicalize()?;
    let source: Value = serde_json::from_reader(fs::File::open(&args[1])?)?;
    let run_id = args[4].to_str().context("Invalid run ID")?;
    ensure!(
        !run_id.contains('/') && !run_id.contains(".."),
        "Invalid run ID"
    );
    let run = root.join("runs").join(run_id);
    fs::create_dir_all(&run)?;
    let pages: Vec<PageSource> = source["pages"]
        .as_array()
        .context("Missing source pages")?
        .iter()
        .map(|p| {
            Ok(PageSource {
                pdf: p["pdf"].as_str().context("Missing PDF")?.to_owned(),
                page: p["page"].as_u64().context("Missing page number")? as usize,
                image: root.join(
                    p["stages"]["original"]["image"]
                        .as_str()
                        .context("Missing image path")?,
                ),
            })
        })
        .collect::<Result<_>>()?;
    ensure!(!pages.is_empty(), "No input pages");
    let threads = 4;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let setup = Instant::now();
    let preference = if std::env::var("IRON_DEVICE").as_deref() == Ok("cpu") {
        DevicePreference::Cpu
    } else {
        DevicePreference::Auto
    };
    let mut orientation = OrientationCorrector::with_preference(
        Path::new(&args[2]),
        Path::new(&args[3]),
        threads,
        preference,
    )?;
    let mut layout = if args.len() == 6 {
        Some(LayoutDetector::with_preference(
            Path::new(&args[2]),
            Path::new(&args[5]),
            threads,
            preference,
        )?)
    } else {
        None
    };
    let layout_options = LayoutOptions::default();
    let model_load_seconds = setup.elapsed().as_secs_f64();
    let border = AdaptiveBorder::default();
    let mut collection = ImageCollection::new(pages)
        .with_device_preference(preference)
        .correct_orientation()
        .remove_border(border);
    if layout.is_some() {
        collection = collection.detect_layout(layout_options);
    }
    let start_rss = current_rss()?;
    let (cpu_before, _) = process_usage()?;
    let start = Instant::now();
    let results = RefCell::new(Accumulator::new());
    collection.run_with_layout(
        &mut orientation,
        layout.as_mut(),
        |page, result| results.borrow_mut().stage(&root, &run, page, result),
        |page, seconds| {
            results.borrow_mut().finish_page(page, seconds);
            Ok(())
        },
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    let (cpu_after, peak_rss) = process_usage()?;
    let Accumulator {
        pages,
        totals,
        cropped,
        footers,
        mut areas,
        ..
    } = results.into_inner();
    let count = pages.len();
    let processing: f64 = totals.values().sum();
    let rates: BTreeMap<_, _> = totals
        .iter()
        .map(|(name, seconds)| (name.clone(), count as f64 / seconds))
        .collect();
    let pdfs = pages
        .iter()
        .map(|p| p["pdf"].as_str().unwrap())
        .collect::<BTreeSet<_>>()
        .len();
    areas.sort_by(|a, b| a.total_cmp(b));
    let median = (areas[(count - 1) / 2] + areas[count / 2]) / 2.;
    let mut summary = json!({"pages":count,"pdfs":pdfs,"elapsed_seconds":elapsed,
        "model_load_seconds":model_load_seconds,"processing_seconds":processing,
        "processing_pages_per_second":count as f64/processing,"end_to_end_pages_per_second":count as f64/elapsed,
        "cpu_seconds":cpu_after-cpu_before,"cpu_percent":100.0*(cpu_after-cpu_before)/elapsed,
        "peak_rss_mib":peak_rss,"start_rss_mib":start_rss,"cpu_threads":threads,
        "stage_seconds":totals,"stage_pages_per_second":rates,
        "blank_border_summary":{"pages_cropped":cropped,"footers_removed":footers,
            "average_area_removed_percent":areas.iter().sum::<f64>()/count as f64,
            "median_area_removed_percent":median,"maximum_area_removed_percent":areas[count-1]}});
    let mut stages = vec![
        json!({"id":"original","label":"Original"}),
        json!({"id":"orientation","label":"Orientation corrected"}),
        json!({"id":"blank_border","label":"Adaptive borders removed"}),
    ];
    let (name, description) = if layout.is_some() {
        stages.push(json!({"id":"layout","label":"PP-DocLayoutV4"}));
        let regions: usize = pages
            .iter()
            .map(|p| {
                p["stages"]["layout"]["metadata"]["region_count"]
                    .as_u64()
                    .unwrap_or(0) as usize
            })
            .sum();
        let empty = pages
            .iter()
            .filter(|p| p["stages"]["layout"]["metadata"]["region_count"].as_u64() == Some(0))
            .count();
        let mut classes = BTreeMap::<String, u64>::new();
        for p in &pages {
            if let Some(counts) = p["stages"]["layout"]["metadata"]["class_counts"].as_object() {
                for (name, value) in counts {
                    *classes.entry(name.clone()).or_default() += value.as_u64().unwrap_or(0);
                }
            }
        }
        summary["layout_summary"] = json!({"regions":regions,"pages_with_no_regions":empty,"class_counts":classes,
            "layout_pages_per_second":rates["layout"],"confidence_threshold":layout_options.confidence_threshold});
        (
            "Rust · preprocessing + PP-DocLayoutV4",
            "Orientation → adaptive borders → PP-DocLayoutV4",
        )
    } else {
        (
            "Rust · orientation + adaptive borders",
            "Cached JPEG input → Rust orientation and adaptive border pipeline",
        )
    };
    let manifest = json!({"id":run_id,"name":name,"description":description,"status":"completed","stages":stages,
        "configuration":{"adaptive_border":border,"layout":if layout.is_some(){Some(layout_options)}else{None},"device_preference":format!("{preference:?}")},
        "metrics":summary,"pages":pages});
    let mut file = BufWriter::new(fs::File::create(run.join("manifest.json"))?);
    serde_json::to_writer_pretty(&mut file, &manifest)?;
    println!("{}", serde_json::to_string_pretty(&manifest["metrics"])?);
    Ok(())
}
