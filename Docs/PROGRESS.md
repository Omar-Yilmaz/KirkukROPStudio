# KirkukROPStudio — Progress & Verification Log

## Milestone: Unified `.NET 8 WPF` + `WebView2` + C# ML Desktop App (Completed)
- **Backup Created:** `_backup_KirkukROPStudio_20261209_004257/` (untouched rollback snapshot).
- **Architecture:** Single `.NET 8 WPF` desktop application (`KirkukROPStudio.exe`) hosting a local offline `WebView2` UI (`https://app.local/` + `https://assets.local/`) wired via JSON message bridge (`WebMessageReceived` / `PostWebMessageAsJson`) to the native C# ML engine (`Engine/RopMlEngine.cs`) and CSV/Excel loader (`Data/CsvDrillingLoader.cs` + `ClosedXML 0.105.1`).
- **Offline Assets Bundled:** `Chart.js 4.4.7` (205 KB) + `KaTeX 0.16.11` (275 KB + 20 `.woff2` fonts) in `WebUI/vendor/`.

## Implemented Features (6 Clean Tabs + 5 Thesis-Grade Additions)
1. **Tab 1 — Data & Multi-Well Manager:** Auto-loads Well K-429 (`84` intervals, TD `1,478 m`), KPI cards, Loaded Wells & Hole-Section tables (`17.5"`, `12.25"`, `8.5"`), filterable intervals table, native `OpenFileDialog` `.csv`/`.xlsx` append & replace.
2. **Tab 2 — 4-Model C# ML Training & Leakage-Free CV:** Constrained Bourgoyne & Young (1974), Ridge Linear, Regularized MLP-ANN (`tanh`, L2), and Hybrid BYM-ANN. Supports **Bit-Run Grouped CV**, **5-Fold CV**, and **Blind Well (Leave-One-Well-Out) CV** (auto-enabled at `>= 2` wells, disabled tooltip at 1 well). Includes **Depth-Track ROP Log** (inverted Y-axis, color-coded by hole section), Predicted-vs-Actual, Residuals, Permutation Feature Importance, 2× high-DPI PNG chart exports, and CSV exports (Metrics, OOF Predictions, ANN Weights).
3. **Tab 3 — Live ROP Predictor & WOB×RPM Optimizer:** Responsive sliders + K-429 section presets (`17.5"`, `12.25"`, `8.5"`), **Out-of-Domain Extrapolation Warning** banner, **Operating Envelope & Drilling Efficiency** readout (`WOB/Db`, `Pp·Q` proxy, `HHP`, explicit note omitting fabricated Teale MSE due to absent surface torque), WOB/RPM sensitivity sweep, and 2D WOB×RPM safe-envelope heatmap with 2× PNG export.
4. **Tab 4 — Live Rendered LaTeX Equations (`KaTeX`):** All 6 governing equations + live auto-generated **Closed-Form Trained ANN Equation (Elkatatny-Style)** with trained weights/biases and one-click **Copy LaTeX (.tex)** to Windows clipboard.
5. **Tab 5 — Research Figures Gallery:** All 5 high-DPI Well K-429 figures with interactive zoom/fit lightbox (`Fit`, `100%`, `150%`, `200%`).
6. **Tab 6 — Bilingual Glossary (EN / AR):** Searchable + category-filtered definitions from `GlossaryRepository.cs` with `dir="rtl"` Arabic typography.

## Exact Verification Output
- **Release Build:** `dotnet build KirkukROPStudio.csproj -c Release -v minimal` -> `Build succeeded. 0 Warning(s), 0 Error(s)` (3.58s).
- **xUnit Tests:** `dotnet test KirkukROPStudio.Tests.csproj -c Release --verbosity minimal` -> `Passed! - Failed: 0, Passed: 4, Skipped: 0, Total: 4, Duration: 2 s` (verified 84-row K-429 CSV load, ClosedXML `.xlsx` import, finite Bit-Group CV metrics across all 4 models, Blind-Well CV guard + 2-well execution, `<50 ms` prediction latency, and 11×11 safe-envelope heatmap).
- **Bundle & Syntax Check:** `JS_SYNTAX_EXIT=0`, `ASSETS_PNG=6`, `KATEX_FONTS=20`, `K429_CSV=True`.
- **Live Launch Check:** `KirkukROPStudio.exe` launched cleanly (`ALIVE=True`, `WV2_PROCS=19` WebView2 processes initialized).

## Exact Next Step
- Run `D:\Workspace\Coding\.NET\KirkukROPStudio\KirkukROPStudio\bin\Release\net8.0-windows\KirkukROPStudio.exe` directly for interactive thesis exploration, or append a second Kirkuk offset well (`.csv`/`.xlsx`) in Tab 1 to unlock **Blind Well (Leave-One-Well-Out) CV**.
