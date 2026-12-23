use anyhow::{Context, Result, ensure};
use iron_processor::document_layout::Region;
use iron_processor::document_regions::{Route, prepare_regions, recognition::LocalRecognizer};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn relative(root: &Path, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("Non-UTF8 path")?
        .to_owned())
}
fn process_sample(pid: u32) -> Option<(f64, f64)> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let hwm = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<f64>()
        .ok()?
        / 1024.;
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let fields: Vec<_> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    let ticks = fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?;
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    Some((ticks / hz, hwm))
}
fn find_server() -> Option<u32> {
    fs::read_dir("/proc")
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .find(|pid| {
            fs::read_to_string(format!("/proc/{pid}/comm"))
                .is_ok_and(|s| s.trim() == "llama-server")
        })
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 3,
        "Usage: recognize_pages VIEWER_ROOT LAYOUT_MANIFEST RUN_ID [PAGE_INDEX ...] (zero-based; omit for all)"
    );
    let root = PathBuf::from(&args[0]).canonicalize()?;
    let source: Value = serde_json::from_reader(fs::File::open(&args[1])?)?;
    let id = &args[2];
    ensure!(!id.contains('/') && !id.contains(".."), "Invalid run ID");
    let run = root.join("runs").join(id);
    fs::create_dir_all(&run)?;
    let pages = source["pages"].as_array().context("Missing pages")?;
    let indexes: Vec<usize> = if args.len() > 3 {
        args[3..]
            .iter()
            .map(|i| i.parse())
            .collect::<std::result::Result<_, _>>()?
    } else {
        (0..pages.len()).collect()
    };
    ensure!(
        indexes.iter().all(|&i| i < pages.len()),
        "Page index outside manifest"
    );
    let server = find_server();
    let self_before = process_sample(std::process::id());
    let server_before = server.and_then(process_sample);
    let mut recognizer = LocalRecognizer {
        port: 8118,
        model: "PaddleOCR-VL-1.8".into(),
    };
    let start = Instant::now();
    let checkpoint_path = run.join("manifest.json");
    let checkpoint: Value = if checkpoint_path.is_file() {
        serde_json::from_reader(fs::File::open(&checkpoint_path)?)?
    } else {
        Value::Null
    };
    let mut results = checkpoint["pages"].as_array().cloned().unwrap_or_default();
    let previous = &checkpoint["metrics"];
    let previous_seconds = previous["elapsed_seconds"].as_f64().unwrap_or(0.);
    let previous_cpu_seconds =
        previous["cpu_percent"].as_f64().unwrap_or(0.) * previous_seconds / 100.;
    let previous_rust_ram = previous["rust_peak_rss_mib"].as_f64().unwrap_or(0.);
    let previous_server_ram = previous["recognition_server_peak_rss_mib"]
        .as_f64()
        .unwrap_or(0.);
    let mut totals: BTreeMap<String, f64> = if previous["stage_seconds"].is_object() {
        serde_json::from_value(previous["stage_seconds"].clone())?
    } else {
        BTreeMap::new()
    };
    let count = |key: &str| previous["recognition_summary"][key].as_u64().unwrap_or(0) as usize;
    let mut skipped = count("skipped_headers_footers_numbers");
    let mut recognized = count("recognized");
    let mut errors = count("errors");
    let mut charts = count("charts_recognized");
    let mut truncated = count("truncated");
    let same_page = |a: &Value, b: &Value| {
        a["pdf"] == b["pdf"]
            && a["page"] == b["page"]
            && a["stages"]["layout"]["image"] == b["stages"]["layout"]["image"]
    };
    ensure!(
        results
            .iter()
            .all(|r| indexes.iter().any(|&i| same_page(r, &pages[i]))),
        "Existing run contains different pages; use a new run ID"
    );
    if !results.is_empty() {
        eprintln!("Resuming after {} completed pages", results.len());
    }
    let mut stages = source["stages"]
        .as_array()
        .context("Missing stages")?
        .clone();
    stages.extend([
        json!({"id":"prepared_regions","label":"Prepare regions"}),
        json!({"id":"recognition","label":"Region recognition"}),
        json!({"id":"assembly","label":"Assembled page"}),
    ]);
    for i in indexes {
        if results.iter().any(|r| same_page(r, &pages[i])) {
            continue;
        }
        let page_start = Instant::now();
        let mut page = pages[i].clone();
        let layout = page["stages"]["layout"].clone();
        let regions: Vec<Region> = serde_json::from_value(layout["metadata"]["regions"].clone())?;
        let image_path = layout["image"].as_str().context("Missing image")?;
        let image = image::open(root.join(image_path))?.into_rgb8();
        let crops = run.join("regions").join(format!("page_{i:03}"));
        fs::create_dir_all(&crops)?;
        eprintln!(
            "Page {i}: {} p{} ({} regions)",
            page["pdf"],
            page["page"],
            regions.len()
        );
        let prepared = prepare_regions(&image, &regions, |id, img| {
            let dst = crops.join(format!("region_{id:03}.jpg"));
            let mut encoder = jpeg_encoder::Encoder::new(fs::File::create(&dst)?, 95);
            encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_1_1);
            encoder.encode(
                img.as_raw(),
                img.width().try_into()?,
                img.height().try_into()?,
                jpeg_encoder::ColorType::Rgb,
            )?;
            relative(&root, &dst)
        })?;
        let page_skips = prepared
            .regions
            .iter()
            .filter(|r| r.route == Route::Skip)
            .count();
        skipped += page_skips;
        let entry = |seconds, metadata| json!({"image":image_path,"width":image.width(),"height":image.height(),"seconds":seconds,"metadata":metadata});
        page["stages"]["prepared_regions"] = entry(
            prepared.seconds,
            json!({"prepared_regions":prepared.regions,"excluded_regions":page_skips,"crop_count":prepared.regions.len()-page_skips}),
        );
        *totals.entry("prepared_regions".into()).or_default() += prepared.seconds;
        let recognized_page = prepared.recognize(
            &mut recognizer,
            |path| Ok(fs::read(root.join(path))?),
            |r| {
                recognized += usize::from(r.prepared.prompt.is_some() && r.error.is_none());
                errors += usize::from(r.error.is_some());
                charts += usize::from(r.prepared.route == Route::Chart && r.error.is_none());
                truncated += usize::from(r.truncated);
                eprintln!(
                    "  {} {} {:?}: {:.2}s {} tokens{} {}",
                    r.prepared.region.id,
                    r.prepared.region.label,
                    r.prepared.route,
                    r.seconds,
                    r.completion_tokens.unwrap_or(0),
                    if r.truncated { " (truncated)" } else { "" },
                    r.error.as_deref().unwrap_or("")
                );
                fs::write(
                    crops.join(format!("region_{:03}.json", r.prepared.region.id)),
                    serde_json::to_vec_pretty(r)?,
                )?;
                Ok(())
            },
        )?;
        page["stages"]["recognition"] = entry(
            recognized_page.seconds,
            json!({"recognized_regions":recognized_page.regions,"backend":"llama.cpp CPU","model":"PaddleOCR-VL-1.8 BF16"}),
        );
        *totals.entry("recognition".into()).or_default() += recognized_page.seconds;
        let assembled = recognized_page.assemble();
        let markdown_path = run.join(format!("page_{i:03}.md"));
        // Markdown links are relative to the exported Markdown file.
        let markdown = assembled.markdown.replace(&format!("runs/{id}/"), "");
        fs::write(&markdown_path, markdown)?;
        page["stages"]["assembly"] = entry(
            assembled.seconds,
            json!({"assembled_blocks":assembled.blocks,"markdown":assembled.markdown,"markdown_file":relative(&root,&markdown_path)?,"excluded_regions":page_skips}),
        );
        *totals.entry("assembly".into()).or_default() += assembled.seconds;
        page["elapsed_seconds"] = json!(page_start.elapsed().as_secs_f64());
        results.push(page);
        let elapsed = previous_seconds + start.elapsed().as_secs_f64();
        let total: f64 = totals.values().sum();
        let n = results.len() as f64;
        let speed: BTreeMap<_, _> = totals.iter().map(|(k, v)| (k, n / v.max(1e-9))).collect();
        let self_after = process_sample(std::process::id());
        let server_after = server.and_then(process_sample);
        let cpu_delta = |before: Option<(f64, f64)>, after: Option<(f64, f64)>| {
            after.zip(before).map(|(a, b)| a.0 - b.0).unwrap_or(0.)
        };
        let cpu = (previous_cpu_seconds
            + cpu_delta(self_before, self_after)
            + cpu_delta(server_before, server_after))
            / elapsed
            * 100.;
        let process_ram = self_after.map(|x| x.1).unwrap_or(0.).max(previous_rust_ram);
        let server_ram = server_after.map(|x| x.1.max(previous_server_ram));
        let manifest = json!({"id":id,"name":"Region recognition and assembly (Rust)","status":"completed",
        "description":"Original layout results reused. New-stage metrics include region cropping, recognition and assembly. Headers, footers and page numbers excluded; chart recognition enabled.",
        "stages":stages,"pages":results,"metrics":{
          "pages":results.len(),"elapsed_seconds":elapsed,"processing_pages_per_second":n/total.max(1e-9),
          "end_to_end_pages_per_second":n/elapsed,"cpu_percent":cpu,"peak_rss_mib":process_ram+server_ram.unwrap_or(0.),
          "rust_peak_rss_mib":process_ram,"recognition_server_peak_rss_mib":server_ram,
          "cpu_threads":4,"stage_pages_per_second":speed,"stage_seconds":totals,
          "recognition_summary":{"recognized":recognized,"skipped_headers_footers_numbers":skipped,"charts_recognized":charts,"errors":errors,"truncated":truncated}
        }});
        let temporary = run.join("manifest.tmp");
        fs::write(&temporary, serde_json::to_vec_pretty(&manifest)?)?;
        fs::rename(temporary, run.join("manifest.json"))?;
        eprintln!("Completed {} page(s) in {:.2}s", results.len(), elapsed);
    }
    Ok(())
}
