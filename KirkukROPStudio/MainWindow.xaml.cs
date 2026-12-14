using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using KirkukROPStudio.Data;
using KirkukROPStudio.Engine;
using KirkukROPStudio.Models;
using Microsoft.Web.WebView2.Core;
using Microsoft.Win32;

namespace KirkukROPStudio;

public partial class MainWindow : Window
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals
    };

    private List<DrillingInterval> _rows = [];
    private FeatureBounds? _bounds;
    private BenchmarkBundle? _bundle;
    private int _nHidden = 4;
    private double _alpha = 8.0;
    private int _epochs = 500;
    private CvMode _cvMode = CvMode.BitGroup;
    private bool _webReady;
    private bool _isTraining;

    public MainWindow()
    {
        InitializeComponent();
        Loaded += MainWindow_Loaded;
    }

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        try
        {
            LoadDefaultK429();
            await InitializeWebViewAsync();
        }
        catch (Exception ex)
        {
            ShowFallbackError(ex.Message);
        }
    }

    private async Task InitializeWebViewAsync()
    {
        string userDataFolder = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "KirkukROPStudio",
            "WebView2");
        Directory.CreateDirectory(userDataFolder);

        var env = await CoreWebView2Environment.CreateAsync(userDataFolder: userDataFolder);
        await WebView.EnsureCoreWebView2Async(env);

        var core = WebView.CoreWebView2;
        core.Settings.IsStatusBarEnabled = false;
        core.Settings.AreDefaultContextMenusEnabled = true;
        core.Settings.AreDevToolsEnabled = true;

        string webUiDir = Path.Combine(AppContext.BaseDirectory, "WebUI");
        string assetsDir = Path.Combine(AppContext.BaseDirectory, "Assets");
        if (!Directory.Exists(webUiDir))
            throw new DirectoryNotFoundException($"WebUI folder not found at: {webUiDir}");

        core.SetVirtualHostNameToFolderMapping("app.local", webUiDir, CoreWebView2HostResourceAccessKind.Allow);
        if (Directory.Exists(assetsDir))
            core.SetVirtualHostNameToFolderMapping("assets.local", assetsDir, CoreWebView2HostResourceAccessKind.Allow);

        core.WebMessageReceived += Core_WebMessageReceived;
        core.Navigate("https://app.local/index.html");
    }

    private void ShowFallbackError(string message)
    {
        WebView.Visibility = Visibility.Collapsed;
        FallbackPanel.Visibility = Visibility.Visible;
        FallbackErrorText.Text = message;
    }

    private void LoadDefaultK429()
    {
        string csvPath = Path.Combine(AppContext.BaseDirectory, "Data", "k429_drilling_data.csv");
        if (!File.Exists(csvPath))
            csvPath = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "Data", "k429_drilling_data.csv");

        _rows = CsvDrillingLoader.LoadFile(csvPath, "K-429");
        _bounds = CsvDrillingLoader.ComputeBounds(_rows);
    }

    private async void Core_WebMessageReceived(object? sender, CoreWebView2WebMessageReceivedEventArgs e)
    {
        try
        {
            using var doc = JsonDocument.Parse(e.WebMessageAsJson);
            var root = doc.RootElement;
            string type = root.TryGetProperty("type", out var tProp) ? tProp.GetString() ?? "" : "";

            switch (type)
            {
                case "ready":
                    _webReady = true;
                    await EnsureTrainedAndSyncAsync();
                    break;

                case "importWell":
                    string mode = root.TryGetProperty("mode", out var mProp) ? mProp.GetString() ?? "append" : "append";
                    await HandleImportWellAsync(string.Equals(mode, "append", StringComparison.OrdinalIgnoreCase));
                    break;

                case "resetK429":
                    LoadDefaultK429();
                    _cvMode = CvMode.BitGroup;
                    await RetrainAndPushAsync("Reloaded Well K-429 baseline (84 intervals).");
                    break;

                case "trainModels":
                    await HandleTrainRequestAsync(root);
                    break;

                case "predictLive":
                    HandlePredictLive(root);
                    break;

                case "optimizeWobRpm":
                    HandleOptimizeWobRpm(root);
                    break;

                case "copyText":
                    string text = root.TryGetProperty("text", out var txt) ? txt.GetString() ?? "" : "";
                    string label = root.TryGetProperty("label", out var lbl) ? lbl.GetString() ?? "Text" : "Text";
                    Clipboard.SetText(text);
                    SendToast("success", $"{label} copied to Windows clipboard.");
                    break;

                case "exportCsv":
                    string kind = root.TryGetProperty("kind", out var kProp) ? kProp.GetString() ?? "metrics" : "metrics";
                    HandleExportCsv(kind);
                    break;

                case "exportPng":
                    string dataUrl = root.TryGetProperty("dataUrl", out var dProp) ? dProp.GetString() ?? "" : "";
                    string fileName = root.TryGetProperty("fileName", out var fProp) ? fProp.GetString() ?? "figure.png" : "figure.png";
                    HandleExportPng(dataUrl, fileName);
                    break;
            }
        }
        catch (Exception ex)
        {
            SendToast("error", ex.Message);
        }
    }

    private async Task EnsureTrainedAndSyncAsync()
    {
        if (_bundle is null)
            await RetrainAndPushAsync(null);
        else
            PushFullState();
    }

    private async Task HandleImportWellAsync(bool append)
    {
        var dlg = new OpenFileDialog
        {
            Title = append ? "Append Well Drilling Data (.csv / .xlsx)" : "Replace Dataset with Well File (.csv / .xlsx)",
            Filter = "Drilling Data (*.csv;*.xlsx)|*.csv;*.xlsx|CSV Files (*.csv)|*.csv|Excel Workbooks (*.xlsx)|*.xlsx"
        };

        if (dlg.ShowDialog(this) != true) return;

        string fallbackWell = Path.GetFileNameWithoutExtension(dlg.FileName);
        var loaded = CsvDrillingLoader.LoadFile(dlg.FileName, fallbackWell);

        if (append)
            _rows = CsvDrillingLoader.RecomputeBitHours(_rows.Concat(loaded));
        else
            _rows = loaded;

        _bounds = CsvDrillingLoader.ComputeBounds(_rows);

        int wells = _rows.Select(r => r.WellId).Distinct(StringComparer.OrdinalIgnoreCase).Count();
        if (_cvMode == CvMode.BlindWell && wells < 2)
            _cvMode = CvMode.BitGroup;

        string action = append ? $"Appended {loaded.Count} intervals from {Path.GetFileName(dlg.FileName)}" : $"Loaded {loaded.Count} intervals from {Path.GetFileName(dlg.FileName)}";
        await RetrainAndPushAsync(action);
    }

    private async Task HandleTrainRequestAsync(JsonElement root)
    {
        if (_isTraining) return;

        if (root.TryGetProperty("nHidden", out var h)) _nHidden = Math.Clamp(h.GetInt32(), 2, 12);
        if (root.TryGetProperty("alpha", out var a)) _alpha = Math.Clamp(a.GetDouble(), 0.1, 40.0);
        if (root.TryGetProperty("epochs", out var ep)) _epochs = Math.Clamp(ep.GetInt32(), 150, 1200);
        if (root.TryGetProperty("cvMode", out var cm))
        {
            _cvMode = cm.GetString() switch
            {
                "kfold" => CvMode.KFold,
                "blindwell" => CvMode.BlindWell,
                _ => CvMode.BitGroup
            };
        }

        await RetrainAndPushAsync("Models retrained cleanly.");
    }

    private async Task RetrainAndPushAsync(string? toastMsg)
    {
        if (_isTraining) return;
        _isTraining = true;
        PostJson(new { type = "trainingState", isTraining = true });

        try
        {
            var rowsSnapshot = _rows.ToList();
            int nH = _nHidden;
            double alp = _alpha;
            int ep = _epochs;
            CvMode mode = _cvMode;

            _bundle = await Task.Run(() => RopMlEngine.TrainAndBenchmark(rowsSnapshot, nH, alp, ep, mode));
            PushFullState();
            if (!string.IsNullOrEmpty(toastMsg))
                SendToast("success", $"{toastMsg} ({_bundle.TrainTimeMs} ms)");
        }
        catch (Exception ex)
        {
            SendToast("error", $"Training error: {ex.Message}");
        }
        finally
        {
            _isTraining = false;
            PostJson(new { type = "trainingState", isTraining = false });
        }
    }

    private void PushFullState()
    {
        if (!_webReady || _bundle is null || _bounds is null) return;

        var rops = _rows.Select(r => r.RopMh).OrderBy(v => v).ToArray();
        double medianRop = rops.Length % 2 == 1
            ? rops[rops.Length / 2]
            : 0.5 * (rops[rops.Length / 2 - 1] + rops[rops.Length / 2]);

        var wellSummaries = _rows
            .GroupBy(r => r.WellId, StringComparer.OrdinalIgnoreCase)
            .Select(g => new
            {
                wellId = g.Key,
                rows = g.Count(),
                minDepth = Math.Round(g.Min(r => r.DepthFromM), 1),
                maxDepth = Math.Round(g.Max(r => r.DepthToM), 1),
                meanRop = Math.Round(g.Average(r => r.RopMh), 2),
                bitRuns = g.Select(r => r.BitNo).Distinct().Count()
            })
            .ToArray();

        var holeSummary = _rows
            .GroupBy(r => Math.Round(r.HoleSizeIn, 2))
            .OrderByDescending(g => g.Key)
            .Select(g => new
            {
                holeSizeIn = g.Key,
                rows = g.Count(),
                depthFromM = Math.Round(g.Min(r => r.DepthFromM), 1),
                depthToM = Math.Round(g.Max(r => r.DepthToM), 1),
                meanRop = Math.Round(g.Average(r => r.RopMh), 2),
                meanWob = Math.Round(g.Average(r => r.WobTon), 2),
                meanRpm = Math.Round(g.Average(r => r.Rpm), 1),
                meanMw = Math.Round(g.Average(r => r.MwGcc), 2)
            })
            .ToArray();

        var defaultPt = new DrillingInterval("SIM", 1, 12.25, 4, 700, 720, 4.0, 8.5, 95, 1300, 1450, 1.12, 0, 22.0);
        var pred = RopMlEngine.PredictAll(_bundle, defaultPt);
        var (wobSweep, rpmSweep) = RopMlEngine.ComputeSensitivities(_bundle, defaultPt);
        var heatmap = RopMlEngine.ComputeWobRpmHeatmap(_bundle, defaultPt, _bounds);

        PostJson(new
        {
            type = "stateSync",
            dataset = new
            {
                rowCount = _rows.Count,
                distinctWells = wellSummaries.Length,
                maxDepthM = Math.Round(_rows.Max(r => r.DepthToM), 1),
                meanRop = Math.Round(_rows.Average(r => r.RopMh), 2),
                medianRop = Math.Round(medianRop, 2),
                peakRop = Math.Round(_rows.Max(r => r.RopMh), 2),
                wellSummaries,
                holeSummary,
                bounds = _bounds,
                previewRows = _rows.Select(r => new
                {
                    r.WellId,
                    r.Day,
                    r.HoleSizeIn,
                    r.BitNo,
                    r.DepthFromM,
                    r.DepthToM,
                    r.DrillHr,
                    ropMh = Math.Round(r.RopMh, 2),
                    r.WobTon,
                    r.Rpm,
                    r.PpPsi,
                    r.QLmin,
                    r.MwGcc,
                    bitCumHr = Math.Round(r.BitCumHr, 1),
                    r.BlindDrilling
                }).ToArray()
            },
            config = new
            {
                nHidden = _nHidden,
                alpha = _alpha,
                epochs = _epochs,
                cvMode = _cvMode switch
                {
                    CvMode.KFold => "kfold",
                    CvMode.BlindWell => "blindwell",
                    _ => "bitgroup"
                }
            },
            training = new
            {
                metrics = _bundle.Metrics,
                cvModeLabel = _bundle.CvModeLabel,
                distinctWells = _bundle.DistinctWells,
                foldCount = _bundle.FoldCount,
                trainTimeMs = _bundle.TrainTimeMs,
                bymCoefficients = _bundle.BymCoefficients,
                oofPoints = _bundle.OofPoints,
                featureImportance = _bundle.FeatureImportance,
                elkatatnyLatex = _bundle.ElkatatnyLatex,
                ensembleSize = _bundle.AnnEnsemble.Count,
                annMu = _bundle.AnnEnsemble[0].Mu,
                annSd = _bundle.AnnEnsemble[0].Sd
            },
            initialPrediction = new
            {
                bym = Math.Round(pred.Bym, 3),
                ridge = Math.Round(pred.Ridge, 3),
                ann = Math.Round(pred.Ann, 3),
                hybrid = Math.Round(pred.Hybrid, 3),
                wobPerIn = Math.Round(defaultPt.WobPerIn, 3),
                hhp = Math.Round(defaultPt.Hhp, 1),
                ppQProxy = Math.Round((defaultPt.PpPsi * defaultPt.QLmin) / 1e5, 2),
                wobSweep,
                rpmSweep,
                heatmap
            },
            glossary = GlossaryRepository.GetAll(),
            figures = GetFiguresCatalog()
        });
    }

    private void HandlePredictLive(JsonElement root)
    {
        if (_bundle is null || _bounds is null) return;

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var pt = ParseSimPoint(root);
        bool includeHeatmap = root.TryGetProperty("includeHeatmap", out var hm) && hm.GetBoolean();

        var pred = RopMlEngine.PredictAll(_bundle, pt);
        var (wobSweep, rpmSweep) = RopMlEngine.ComputeSensitivities(_bundle, pt);
        HeatmapGrid? heatmap = includeHeatmap ? RopMlEngine.ComputeWobRpmHeatmap(_bundle, pt, _bounds) : null;
        sw.Stop();

        PostJson(new
        {
            type = "predictionResult",
            elapsedMs = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
            bym = Math.Round(pred.Bym, 3),
            ridge = Math.Round(pred.Ridge, 3),
            ann = Math.Round(pred.Ann, 3),
            hybrid = Math.Round(pred.Hybrid, 3),
            wobPerIn = Math.Round(pt.WobPerIn, 3),
            hhp = Math.Round(pt.Hhp, 1),
            ppQProxy = Math.Round((pt.PpPsi * pt.QLmin) / 1e5, 2),
            wobSweep,
            rpmSweep,
            heatmap
        });
    }

    private void HandleOptimizeWobRpm(JsonElement root)
    {
        if (_bundle is null || _bounds is null) return;
        var pt = ParseSimPoint(root);
        var heatmap = RopMlEngine.ComputeWobRpmHeatmap(_bundle, pt, _bounds);
        var optPt = pt with { WobTon = heatmap.SafeOptWob, Rpm = heatmap.SafeOptRpm };
        var pred = RopMlEngine.PredictAll(_bundle, optPt);
        var curPred = RopMlEngine.PredictAll(_bundle, pt);
        double gain = ((pred.Hybrid - curPred.Hybrid) / Math.Max(curPred.Hybrid, 1e-6)) * 100.0;
        var (wobSweep, rpmSweep) = RopMlEngine.ComputeSensitivities(_bundle, optPt);

        PostJson(new
        {
            type = "optimizationResult",
            safeOptWob = heatmap.SafeOptWob,
            safeOptRpm = heatmap.SafeOptRpm,
            safeOptRop = Math.Round(pred.Hybrid, 3),
            gainPct = Math.Round(gain, 1),
            bym = Math.Round(pred.Bym, 3),
            ridge = Math.Round(pred.Ridge, 3),
            ann = Math.Round(pred.Ann, 3),
            hybrid = Math.Round(pred.Hybrid, 3),
            wobPerIn = Math.Round(optPt.WobPerIn, 3),
            hhp = Math.Round(optPt.Hhp, 1),
            ppQProxy = Math.Round((optPt.PpPsi * optPt.QLmin) / 1e5, 2),
            wobSweep,
            rpmSweep,
            heatmap
        });
    }

    private static DrillingInterval ParseSimPoint(JsonElement root)
    {
        double GetD(string name, double fallback) =>
            root.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.Number ? p.GetDouble() : fallback;

        double depth = GetD("depthM", 710.0);
        double hole = GetD("holeSizeIn", 12.25);
        double wob = GetD("wobTon", 8.5);
        double rpm = GetD("rpm", 95.0);
        double pp = GetD("ppPsi", 1300.0);
        double q = GetD("qLmin", 1450.0);
        double mw = GetD("mwGcc", 1.12);
        double wear = GetD("bitCumHr", 22.0);
        int blind = root.TryGetProperty("blindDrilling", out var b) && b.GetBoolean() ? 1 : 0;

        return new DrillingInterval("SIM", 1, hole, 1, depth - 5.0, depth + 5.0, 2.0, wob, rpm, pp, q, mw, blind, wear);
    }

    private void HandleExportCsv(string kind)
    {
        if (_bundle is null) return;
        string defaultName = kind switch
        {
            "predictions" => "k429_oof_predictions.csv",
            "weights" => "k429_ann_weights.csv",
            _ => "k429_model_metrics.csv"
        };

        var dlg = new SaveFileDialog
        {
            Title = "Export Thesis CSV",
            FileName = defaultName,
            Filter = "CSV File (*.csv)|*.csv"
        };
        if (dlg.ShowDialog(this) != true) return;

        string csv = kind switch
        {
            "predictions" => RopMlEngine.ExportPredictionsCsv(_bundle),
            "weights" => RopMlEngine.ExportWeightsCsv(_bundle.AnnEnsemble[0]),
            _ => RopMlEngine.ExportMetricsCsv(_bundle.Metrics)
        };

        File.WriteAllText(dlg.FileName, csv, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        SendToast("success", $"Exported {Path.GetFileName(dlg.FileName)}.");
    }

    private void HandleExportPng(string dataUrl, string defaultName)
    {
        const string prefix = "data:image/png;base64,";
        if (!dataUrl.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Invalid PNG data URL from chart export.");

        var dlg = new SaveFileDialog
        {
            Title = "Save High-DPI Thesis Figure (PNG)",
            FileName = defaultName,
            Filter = "PNG Image (*.png)|*.png"
        };
        if (dlg.ShowDialog(this) != true) return;

        byte[] bytes = Convert.FromBase64String(dataUrl[prefix.Length..]);
        File.WriteAllBytes(dlg.FileName, bytes);
        SendToast("success", $"Saved high-DPI figure: {Path.GetFileName(dlg.FileName)}.");
    }

    private static object[] GetFiguresCatalog() =>
    [
        new
        {
            id = "fig1",
            title = "Figure 1 — Well K-429 Days-vs-Depth & Casing Profile",
            file = "fig1_well_time_and_depth_curve.png",
            url = "https://assets.local/fig1_well_time_and_depth_curve.png",
            caption = "Drilling time vs. measured depth (0–1,478 m TD) showing 17.5\", 12.25\", and 8.5\" hole sections, casing points, and lost-circulation intervals."
        },
        new
        {
            id = "fig2",
            title = "Figure 2 — Feature Correlation Matrix & Hole-Section ROP Boxplots",
            file = "fig2_correlation_and_hole_boxplots.png",
            url = "https://assets.local/fig2_correlation_and_hole_boxplots.png",
            caption = "Spearman/Pearson correlations among surface drilling parameters alongside ROP dispersion across 17.5\", 12.25\", and 8.5\" hole sections."
        },
        new
        {
            id = "fig3",
            title = "Figure 3 — Bit Runs & Cumulative Tooth Wear Progression",
            file = "fig3_bit_runs_and_wear.png",
            url = "https://assets.local/fig3_bit_runs_and_wear.png",
            caption = "Bit-by-bit footage and cumulative on-bottom rotating hours (h) illustrating progressive ROP decay within each bit run."
        },
        new
        {
            id = "fig4",
            title = "Figure 4 — 4-Model Benchmark (Random CV vs. Bit-Run Grouped CV)",
            file = "k429_model_benchmark.png",
            url = "https://assets.local/k429_model_benchmark.png",
            caption = "Leakage-free cross-validation benchmark comparing Bourgoyne-Young (1974), Ridge, MLP-ANN, and Physics-Guided Hybrid BYM-ANN."
        },
        new
        {
            id = "fig5",
            title = "Figure 5 — WOB & RPM Sensitivity & Operating Envelope",
            file = "k429_rop_sensitivity.png",
            url = "https://assets.local/k429_rop_sensitivity.png",
            caption = "Physically smooth response curves verifying that L2-regularized MLP-ANN and Hybrid models respect monotonic drilling mechanics."
        }
    ];

    private void SendToast(string level, string message) =>
        PostJson(new { type = "toast", level, message });

    private void PostJson(object payload)
    {
        if (WebView.CoreWebView2 is null) return;
        string json = JsonSerializer.Serialize(payload, JsonOpts);
        Dispatcher.Invoke(() => WebView.CoreWebView2.PostWebMessageAsJson(json));
    }
}
