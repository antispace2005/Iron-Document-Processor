# Iron processing flow

```mermaid
flowchart TD
    A[PDF or scan folder] --> B[Rasterize pages]
    B --> C[PP-LCNet orientation]
    C --> D[Adaptive blank-border crop]
    D --> E[PP-DocLayoutV4 layout and reading order]
    E --> F[Rectify individual regions]
    F --> G{Region routing}
    G -->|Text, headings, headers, footers| H[OCRia-nano 1.5.2]
    G -->|Formulas, math-bearing text, charts, tables| I[PaddleOCR-VL 1.8]
    G -->|Images and seals| J[Retain source crop]
    H --> K[Assemble page]
    I --> K
    J --> K
    K --> L[Document reconstruction in Rust]
    L --> M[Trained table, paragraph and graphic classifiers]
    M --> N[Formatting repair and source provenance]
    N --> O[Markdown, linked image assets and document JSON]
    B -.-> P[Staged HTML viewer and resumable checkpoints]
    E -.-> P
    K -.-> P
    O -.-> P
```

Page orientation and layout preserve document order. Adaptive cropping removes blank margins while the production configuration keeps headers and footers. Region routing sends text containing detected formulas to Paddle together with its surrounding paragraph. Chart recognition preserves the original crop and adds the extracted data table. Rust reconstruction uses the Paddle portable tree classifiers for compatible continuation and grouping candidates, then emits Markdown and source-region provenance.
