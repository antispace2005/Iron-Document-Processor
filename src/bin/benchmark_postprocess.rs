//! Reconstruct documents from a cached recognition manifest, without OCR.
use anyhow::{Context, Result, ensure};
use iron_processor::{
    document_regions::RecognizedRegion,
    postprocessing::{DocumentPostProcessor, PageInput},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}
fn write(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let temp = path.with_extension("tmp");
    fs::write(&temp, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temp, path)?;
    Ok(())
}
fn relative(root: &Path, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("Invalid path")?
        .to_owned())
}
fn rss() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return 0.;
    }
    unsafe { usage.assume_init() }.ru_maxrss as f64 / 1024.
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=5).contains(&args.len()),
        "Usage: benchmark_postprocess VIEWER_ROOT RECOGNITION_MANIFEST RUN_ID [MODEL_BUNDLE [RULES_MANIFEST]]"
    );
    let root = PathBuf::from(&args[0]).canonicalize()?;
    let source = read(Path::new(&args[1]))?;
    let run_id = &args[2];
    ensure!(
        !run_id.contains('/') && !run_id.contains(".."),
        "Invalid run ID"
    );
    let run = root.join("runs").join(run_id);
    let documents = run.join("documents");
    let page_dir = run.join("pages");
    fs::create_dir_all(&documents)?;
    fs::create_dir_all(&page_dir)?;
    let pages = source["pages"].as_array().context("No input pages")?;
    ensure!(!pages.is_empty(), "Empty input");
    let mut groups: Vec<(String, Vec<&Value>)> = Vec::new();
    let mut indexes = HashMap::new();
    for p in pages {
        let pdf = p["pdf"].as_str().context("Missing PDF name")?;
        let i = *indexes.entry(pdf.to_owned()).or_insert_with(|| {
            groups.push((pdf.to_owned(), Vec::new()));
            groups.len() - 1
        });
        groups[i].1.push(p);
    }
    let model_start = Instant::now();
    let processor = if let Some(bundle) = args.get(3) {
        DocumentPostProcessor::with_classifiers(Path::new(bundle))?
    } else {
        DocumentPostProcessor::default()
    };
    let model_load_seconds = model_start.elapsed().as_secs_f64();
    let learned = args.get(3).is_some();
    let mut classifier_counts = BTreeMap::<String, (usize, usize)>::new();
    let mut results = Vec::new();
    let mut document_entries = Vec::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut processing_seconds = 0.;
    let start = Instant::now();
    for (doc_index, (name, mut group)) in groups.into_iter().enumerate() {
        group.sort_by_key(|p| p["page"].as_u64().unwrap_or_default());
        let inputs = group
            .iter()
            .map(|p| {
                let layout = &p["stages"]["layout"];
                let regions: Vec<RecognizedRegion> = serde_json::from_value(
                    p["stages"]["assembly"]["metadata"]["assembled_blocks"].clone(),
                )?;
                Ok(PageInput {
                    page: p["page"].as_u64().context("Missing page index")? as usize,
                    width: layout["width"].as_u64().context("Missing width")? as u32,
                    height: layout["height"].as_u64().context("Missing height")? as u32,
                    regions,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let doc_start = Instant::now();
        let doc =
            processor.reconstruct(inputs, |crop| Ok(image::open(root.join(crop))?.into_rgb8()))?;
        let elapsed = doc_start.elapsed().as_secs_f64();
        for decision in &doc.classifier_decisions {
            let counts = classifier_counts
                .entry(decision.family.clone())
                .or_default();
            counts.0 += 1;
            if decision.probability >= decision.threshold {
                counts.1 += 1;
            }
        }
        processing_seconds += elapsed;
        let doc_md = documents.join(format!("document_{doc_index:03}.md"));
        let doc_json = documents.join(format!("document_{doc_index:03}.json"));
        fs::write(&doc_md, doc.markdown("../../../"))?;
        write(&doc_json, &doc)?;
        let event_counts = doc.event_counts();
        for (key, value) in &event_counts {
            *counts.entry(key.clone()).or_default() += value;
        }
        document_entries.push(json!({"pdf":name,"page_count":group.len(),"markdown_file":relative(&root,&doc_md)?,"json_file":relative(&root,&doc_json)?,"events":event_counts,"seconds":elapsed}));
        for (page, original) in doc.pages.iter().zip(group) {
            let mut output = original.clone();
            let page_decisions: Vec<_> = doc
                .classifier_decisions
                .iter()
                .filter(|d| d.sources.iter().any(|s| s.page == page.page))
                .collect();
            let page_events: Vec<_> = doc
                .events
                .iter()
                .filter(|e| e.sources.iter().any(|s| s.page == page.page))
                .collect();
            let page_markdown =
                page_dir.join(format!("doc_{doc_index:03}_page_{:03}.md", page.page));
            let markdown = page.markdown("");
            fs::write(&page_markdown, page.markdown("../../../"))?;
            let mut blocks = page.viewer_blocks();
            // A source page can be entirely connected to a preceding block.
            if blocks.is_empty() {
                blocks.push(json!({"label":"text","route":"ocr","text":"This page's retained content is connected to the reconstructed document on another page.","crop":null,"truncated":false,"error":null}));
            }
            let layout = &original["stages"]["layout"];
            let seconds = elapsed / doc.pages.len() as f64;
            output["stages"]["reconstruction"] = json!({
                "image":layout["image"],"width":layout["width"],"height":layout["height"],"seconds":seconds,
                "metadata":{"assembled_blocks":blocks,"markdown":markdown,"markdown_file":relative(&root,&page_markdown)?,
                    "document_markdown_file":relative(&root,&doc_md)?,"document_json_file":relative(&root,&doc_json)?,"reconstruction_events":page_events,
                    "events_on_page":page_events.len(),"document_pages":doc.pages.len(),"classifier_decisions":page_decisions}
            });
            output["elapsed_seconds"] = json!(seconds);
            results.push(output);
        }
    }
    let n = results.len();
    let elapsed = start.elapsed().as_secs_f64();
    // Comparison data is loaded after the measured reconstruction so the
    // baseline manifest does not inflate trained-mode peak memory.
    let reconstruction_peak_rss = rss();
    let baseline = args.get(4).map(|path| read(Path::new(path))).transpose()?;
    let mut baseline_pages = HashMap::new();
    if let Some(m) = &baseline {
        ensure!(
            m["configuration"]["source_run"] == source["id"],
            "Baseline recognition source differs"
        );
        for p in m["pages"].as_array().context("Missing baseline pages")? {
            baseline_pages.insert(
                (
                    p["pdf"].as_str().context("Missing baseline PDF")?,
                    p["page"].as_u64().context("Missing baseline page")?,
                ),
                p,
            );
        }
        ensure!(
            baseline_pages.len() == pages.len(),
            "Baseline page count differs"
        );
    }

    if baseline.is_some() {
        for output in &mut results {
            let key = (
                output["pdf"].as_str().unwrap(),
                output["page"].as_u64().unwrap(),
            );
            let reference = baseline_pages
                .get(&key)
                .context("Missing matching baseline page")?;
            output["stages"]["rules_reconstruction"] =
                reference["stages"]["reconstruction"].clone();
        }
    }

    let mut stages = source["stages"]
        .as_array()
        .context("Missing stages")?
        .clone();
    if baseline.is_some() {
        stages.push(json!({"id":"rules_reconstruction","label":"Rule-based reconstruction"}));
    }
    stages.push(json!({"id":"reconstruction","label":if learned {"Trained reconstruction"} else {"Document reconstruction"}}));
    let manifest = json!({"id":run_id,"name":if learned {"Document reconstruction · Paddle trained classifiers"} else {"Document reconstruction · Rust postprocessor"},"status":"completed",
        "description":"Post-processing only on cached MultiProcessor outputs. Merge continued tables, reconnect text flow, group graphics and repair formatting. Source page and region provenance retained.",
        "configuration":{"postprocessor":"document","source_run":source["id"],"options":processor.options,"classifier_mode":if learned {"paddle-trained"} else {"rules"},"model_bundle":args.get(3)},
        "rule_baseline":baseline.as_ref().map(|m|json!({"run":m["id"],"metrics":m["metrics"]})),
        "stages":stages,"pages":results,"documents":document_entries,
        "metrics":{"pages":n,"documents":document_entries.len(),"elapsed_seconds":elapsed,
            "postprocessing_seconds":processing_seconds,"processing_pages_per_second":n as f64/processing_seconds.max(1e-9),
            "end_to_end_pages_per_second":n as f64/elapsed.max(1e-9),"peak_rss_mib":reconstruction_peak_rss,
            "stage_pages_per_second":{"reconstruction":n as f64/processing_seconds.max(1e-9)},
            "reconstruction_events":counts,"event_count":counts.values().sum::<usize>(),"model_load_seconds":model_load_seconds,"classifier_counts":classifier_counts}
    });
    write(&run.join("manifest.json"), &manifest)?;
    println!(
        "Processed {n} pages in {} documents in {:.3}s (postprocessing {:.3}s)",
        document_entries.len(),
        elapsed,
        processing_seconds
    );
    println!("Reconstruction events: {}", serde_json::to_string(&counts)?);
    Ok(())
}
