# Iron Document Processor

A local Rust document parser for PDFs and scanned pages. Iron uses OCRia-nano 1.5.2 for text and PaddleOCR-VL 1.8 for formulas, formula-bearing text, tables and charts. It exports LLM-ready Markdown with linked image assets, an inspectable JSON representation and a staged HTML viewer.

[Pipeline flowchart](FLOWCHART.md)

## Requirements

- Rust (2024 edition), Linux, Poppler (`pdfinfo`, `pdftoppm`), curl and the OpenCL loader.
- ONNX Runtime 1.32 or a compatible API-31 library.
- llama.cpp `llama-server` with PaddleOCR-VL multimodal support.
- Model files stored locally, outside the Git repository.

| Model directory | Download |
|---|---|
| `PP-LCNet_x1_0_doc_ori_onnx` | [Page orientation ONNX](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx) |
| `PP-DocLayoutV4_onnx` | [Document layout ONNX](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx) |
| `OCRia-nano-1.5.2` | [OCRia-nano v1.5.2](https://huggingface.co/llamaindex/OCRia-nano/tree/v1.5.2) |
| `PaddleOCR-VL-1.8-GGUF` | [Recognition GGUF and visual projector](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF) |

Download the official [Paddle document reconstruction bundle](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/PaddleOCR-VL-1.8-doc-postprocess-models.tar.gz) and extract its `PaddleOCR-VL-1.8-doc-postprocess-models` directory. Iron uses the table, paragraph and graphic classifier families.

## Usage

Build the production executable from the repository root.

```bash
cargo build --release --bin iron_parse
```

Run on a directory of PDFs and/or JPEG/PNG scans. Nested folders are preserved in the document exports. Images in the same folder form a multi-page document.

```bash
target/release/iron_parse \
  ./input ./test_viewer 2026-12-23-example \
  /path/to/models /path/to/libonnxruntime.so \
  /path/to/llama-server /path/to/PaddleOCR-VL-1.8-doc-postprocess-models \
  --dpi 200 --threads 4
```

Headers, footers and page numbers are retained by default. Optional `--skip-header` and `--skip-footer` flags change that setting. ONNX provider selection is automatic. Set `IRON_GPU_LAYERS` to the number of layers to offload when using a GPU-enabled llama.cpp build. The default local recognition configuration uses the CPU.

The same command with the same run ID resumes saved page and region checkpoints. The internal llama.cpp server binds to localhost, and input data stays on the machine.

### Output

```
test_viewer/runs/<run-id>/
  documents/<source path>/
    document.md      # reconstructed text, formulas, tables and chart/image links
    document.json    # source regions, reconstruction decisions and structured blocks
    assets/          # source chart and image crops
    pages/           # reconstructed page Markdown
  manifest.json      # staged results and throughput
  regions/           # source-region crops and recognition checkpoints
```

To inspect intermediate results, serve the viewer directory.

```bash
python3 -m http.server 5500 --directory test_viewer
```

Open [localhost:5500](http://127.0.0.1:5500). The run registers automatically and updates as pages finish.

## Implementation

The Rust modules cover preprocessing, layout, region routing, OCRia ONNX recognition, local Paddle recognition and trained document reconstruction. The OCRia adapter includes upstream LiteParse code and its license. The Paddle classifier weights are loaded at runtime. Model weights and input/output documents are kept out of source control.
