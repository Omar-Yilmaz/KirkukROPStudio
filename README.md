# Kirkuk ROP Studio — .NET 8 WPF + Integrated C# Machine Learning Package

Complete research package for **Prediction of Rate of Penetration (ROP) Using Artificial Neural Networks** (Department of Petroleum Engineering, University of Kirkuk).

## Folder Map

- `KirkukROPStudio/` — Ready-to-build **.NET 8 WPF Desktop App** (`KirkukROPStudio.csproj`) with integrated C# ML engine (`Engine/RopMlEngine.cs`: Constrained Bourgoyne-Young 1974, Ridge, MLP-ANN, Hybrid BYM-ANN, WOB×RPM Optimizer) and a built-in **Bilingual English/Arabic Glossary Tab** (`Data/GlossaryRepository.cs`).
- `Data/` — Complete Well K-429 Excel workbook (`K429_Drilling_Data.xlsx`, all 178 days + ML tab), clean ML CSV (`k429_drilling_data.csv`), verified metrics (`k429_model_metrics.csv`), and exported ANN weights (`k429_ann_weights.csv`).
- `Docs/` — Print-ready University of Kirkuk Research Proposal PDF (`ROP_ANN_Research_Proposal.pdf`) + high-DPI diagnostic charts (`k429_model_benchmark.png`, `k429_rop_sensitivity.png`).
- `Web_Studio/` — Zero-install browser version (`ROP_ANN_Studio.html`, supports `.xlsx` & `.csv` drag-and-drop).
- `Python_Reference/` — Standalone NumPy/SciPy verification script (`k429_rop_research_pipeline.py`).

## How to Run the .NET 8 Desktop App on Windows (PowerShell)

1. Install **.NET 8 Desktop SDK** on Windows if not already installed.
2. Open PowerShell inside the extracted `KirkukROPStudio` folder and run:

```powershell
cd KirkukROPStudio
dotnet build
dotnet run
```

## Verification & Honesty Note

- The Python pipeline, Excel workbook (`K429_Drilling_Data.xlsx`), Research Proposal PDF, and Web Studio (`ROP_ANN_Studio.html`) were all executed and visually inspected in the sandbox.
- The `.NET 8 WPF` C# project was **not compiled** inside the Linux sandbox because the `.NET` SDK is not installed in the sandbox environment; run `dotnet build` on Windows to verify compilation locally.
