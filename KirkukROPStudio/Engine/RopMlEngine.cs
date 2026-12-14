using System.Globalization;
using System.Text;
using KirkukROPStudio.Models;

namespace KirkukROPStudio.Engine;

public sealed class AnnModel
{
    public required double[,] W1 { get; init; }
    public required double[] B1 { get; init; }
    public required double[] W2 { get; init; }
    public required double B2 { get; init; }
    public required double[] Mu { get; init; }
    public required double[] Sd { get; init; }
    public int HiddenCount => B1.Length;

    public double PredictOne(double[] x)
    {
        double pred = B2;
        int d = x.Length;
        for (int k = 0; k < HiddenCount; k++)
        {
            double s = B1[k];
            for (int j = 0; j < d; j++)
                s += ((x[j] - Mu[j]) / Sd[j]) * W1[j, k];
            pred += Math.Tanh(s) * W2[k];
        }
        return Math.Max(0.05, pred);
    }
}

public sealed class RidgeModel
{
    public required double[] Weights { get; init; }
    public required double[] Mu { get; init; }
    public required double[] Sd { get; init; }

    public double PredictOne(double[] x)
    {
        double s = Weights[0];
        for (int j = 0; j < x.Length; j++)
            s += Weights[j + 1] * ((x[j] - Mu[j]) / Sd[j]);
        return Math.Max(0.05, s);
    }
}

public sealed class BenchmarkBundle
{
    public required List<ModelMetricRow> Metrics { get; init; }
    public required double[] BymCoefficients { get; init; }
    public required RidgeModel Ridge { get; init; }
    public required List<AnnModel> AnnEnsemble { get; init; }
    public required List<AnnModel> HybridEnsemble { get; init; }
    public required bool IsMultiWellBlindCv { get; init; }
    public required CvMode SelectedCvMode { get; init; }
    public required string CvModeLabel { get; init; }
    public required int DistinctWells { get; init; }
    public required int FoldCount { get; init; }
    public required long TrainTimeMs { get; init; }
    public required List<OofPoint> OofPoints { get; init; }
    public required List<FeatureImportanceItem> FeatureImportance { get; init; }
    public required string ElkatatnyLatex { get; init; }
}

public static class RopMlEngine
{
    public static readonly string[] FeatureNames =
    [
        "mid_depth_m", "hole_size_in", "wob_ton", "rpm",
        "pp_psi", "q_lmin", "mw_gcc", "bit_cum_hr", "blind_drilling"
    ];

    public static readonly string[] FeatureLabels =
    [
        "Mid Depth (m)", "Hole Size (in)", "WOB (ton)", "Rotary Speed (RPM)",
        "Pump Pressure (psi)", "Flow Rate (L/min)", "Mud Weight (g/cc)", "Bit Wear (cum hr)", "Blind Drilling (0/1)"
    ];

    public static readonly string[] FeatureLatexSymbols =
    [
        "D", "D_b", "W", "N", "P_p", "Q", "\\rho_m", "h", "I_{\\text{blind}}"
    ];

    public static double[] ToFeatureVector(DrillingInterval r) =>
    [
        r.MidDepthM, r.HoleSizeIn, r.WobTon, r.Rpm,
        r.PpPsi, r.QLmin, r.MwGcc, r.BitCumHr, r.BlindDrilling
    ];

    public static BenchmarkBundle TrainAndBenchmark(
        IReadOnlyList<DrillingInterval> rows,
        int nHidden = 4,
        double alpha = 8.0,
        int epochs = 500,
        CvMode cvMode = CvMode.BitGroup)
    {
        if (rows.Count < 10)
            throw new ArgumentException("At least 10 drilling intervals are required for cross-validation.");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var xAll = rows.Select(ToFeatureVector).ToArray();
        var yAll = rows.Select(r => r.RopMh).ToArray();

        int distinctWells = rows.Select(r => r.WellId).Distinct(StringComparer.OrdinalIgnoreCase).Count();
        if (cvMode == CvMode.BlindWell && distinctWells < 2)
            throw new InvalidOperationException("Blind Well (Leave-One-Well-Out) CV requires at least 2 distinct wells. Load another well file first.");

        var randFolds = BuildFolds(rows, CvMode.KFold);
        var activeFolds = BuildFolds(rows, cvMode);

        double[] RunCv(List<int[]> folds, string kind)
        {
            var oof = new double[rows.Count];
            foreach (var teIdx in folds)
            {
                var teSet = new HashSet<int>(teIdx);
                var trRows = new List<DrillingInterval>();
                var xTr = new List<double[]>();
                var yTr = new List<double>();
                var teRows = new List<DrillingInterval>();
                var xTe = new List<double[]>();

                for (int i = 0; i < rows.Count; i++)
                {
                    if (teSet.Contains(i)) { teRows.Add(rows[i]); xTe.Add(xAll[i]); }
                    else { trRows.Add(rows[i]); xTr.Add(xAll[i]); yTr.Add(yAll[i]); }
                }

                double[] preds;
                if (kind == "bym")
                {
                    var coef = FitBym(trRows);
                    preds = teRows.Select(r => PredictBym(coef, r)).ToArray();
                }
                else if (kind == "ridge")
                {
                    var m = FitRidge(xTr.ToArray(), yTr.ToArray(), 12.0);
                    preds = xTe.Select(m.PredictOne).ToArray();
                }
                else if (kind == "ann")
                {
                    var ens = FitAnnEnsemble(xTr.ToArray(), yTr.ToArray(), nHidden, alpha, epochs);
                    preds = xTe.Select(x => PredictEnsemble(ens, x)).ToArray();
                }
                else
                {
                    var coef = FitBym(trRows);
                    var xhTr = xTr.Select((x, i) => AppendScalar(x, PredictBym(coef, trRows[i]))).ToArray();
                    var xhTe = xTe.Select((x, i) => AppendScalar(x, PredictBym(coef, teRows[i]))).ToArray();
                    var ens = FitAnnEnsemble(xhTr, yTr.ToArray(), nHidden, alpha, epochs);
                    preds = xhTe.Select(x => PredictEnsemble(ens, x)).ToArray();
                }

                for (int k = 0; k < teIdx.Length; k++) oof[teIdx[k]] = preds[k];
            }
            return oof;
        }

        double[] bymRandOof = RunCv(randFolds, "bym");
        double[] rdgRandOof = RunCv(randFolds, "ridge");
        double[] annRandOof = RunCv(randFolds, "ann");
        double[] hybRandOof = RunCv(randFolds, "hybrid");

        double[] bymActOof = cvMode == CvMode.KFold ? bymRandOof : RunCv(activeFolds, "bym");
        double[] rdgActOof = cvMode == CvMode.KFold ? rdgRandOof : RunCv(activeFolds, "ridge");
        double[] annActOof = cvMode == CvMode.KFold ? annRandOof : RunCv(activeFolds, "ann");
        double[] hybActOof = cvMode == CvMode.KFold ? hybRandOof : RunCv(activeFolds, "hybrid");

        var bymR = Eval(yAll, bymRandOof);
        var bymG = Eval(yAll, bymActOof);
        var rdgR = Eval(yAll, rdgRandOof);
        var rdgG = Eval(yAll, rdgActOof);
        var annR = Eval(yAll, annRandOof);
        var annG = Eval(yAll, annActOof);
        var hybR = Eval(yAll, hybRandOof);
        var hybG = Eval(yAll, hybActOof);

        var metrics = new List<ModelMetricRow>
        {
            new("Constrained Bourgoyne-Young (1974)", bymR.R2, bymR.Rmse, bymG.R2, bymG.Rmse, bymG.Mae, bymG.Aape),
            new("Ridge Regression (Linear ML)", rdgR.R2, rdgR.Rmse, rdgG.R2, rdgG.Rmse, rdgG.Mae, rdgG.Aape),
            new($"MLP-ANN ({nHidden}h, alpha={alpha:0.0})", annR.R2, annR.Rmse, annG.R2, annG.Rmse, annG.Mae, annG.Aape),
            new($"Hybrid BYM-ANN ({nHidden}h)", hybR.R2, hybR.Rmse, hybG.R2, hybG.Rmse, hybG.Mae, hybG.Aape),
        };

        // Full fits for What-If Simulator, PFI & Export
        var bymFull = FitBym(rows);
        var ridgeFull = FitRidge(xAll, yAll, 12.0);
        var annFull = FitAnnEnsemble(xAll, yAll, nHidden, alpha, epochs);
        var xhFull = xAll.Select((x, i) => AppendScalar(x, PredictBym(bymFull, rows[i]))).ToArray();
        var hybFull = FitAnnEnsemble(xhFull, yAll, nHidden, alpha, epochs);

        var oofPoints = Enumerable.Range(0, rows.Count)
            .Select(i => new OofPoint(
                i,
                rows[i].WellId,
                rows[i].HoleSizeIn,
                rows[i].BitNo,
                rows[i].MidDepthM,
                yAll[i],
                bymActOof[i],
                rdgActOof[i],
                annActOof[i],
                hybActOof[i]))
            .OrderBy(p => p.MidDepthM)
            .ToList();

        var pfi = ComputePermutationImportance(annFull, xAll, yAll);
        string cvLabel = cvMode switch
        {
            CvMode.BitGroup => $"Bit-Run Grouped CV ({activeFolds.Count} folds)",
            CvMode.KFold => $"5-Fold Random CV ({activeFolds.Count} folds)",
            CvMode.BlindWell => $"Leave-One-Well-Out Blind CV ({distinctWells} wells)",
            _ => "Bit-Run Grouped CV"
        };

        sw.Stop();

        return new BenchmarkBundle
        {
            Metrics = metrics,
            BymCoefficients = bymFull,
            Ridge = ridgeFull,
            AnnEnsemble = annFull,
            HybridEnsemble = hybFull,
            IsMultiWellBlindCv = cvMode == CvMode.BlindWell,
            SelectedCvMode = cvMode,
            CvModeLabel = cvLabel,
            DistinctWells = distinctWells,
            FoldCount = activeFolds.Count,
            TrainTimeMs = sw.ElapsedMilliseconds,
            OofPoints = oofPoints,
            FeatureImportance = pfi,
            ElkatatnyLatex = BuildElkatatnyLatex(annFull[0], annFull.Count),
        };
    }

    public static (double Ann, double Hybrid, double Bym, double Ridge) PredictAll(BenchmarkBundle b, DrillingInterval pt)
    {
        var x = ToFeatureVector(pt);
        double pAnn = PredictEnsemble(b.AnnEnsemble, x);
        double pBym = PredictBym(b.BymCoefficients, pt);
        double pRdg = b.Ridge.PredictOne(x);
        double pHyb = PredictEnsemble(b.HybridEnsemble, AppendScalar(x, pBym));
        return (pAnn, pHyb, pBym, pRdg);
    }

    public static OptimizationResult OptimizeWobRpm(BenchmarkBundle b, DrillingInterval current)
    {
        double curRop = PredictAll(b, current).Ann;
        double bestWob = current.WobTon, bestRpm = current.Rpm, bestRop = curRop;

        for (double wob = 4.0; wob <= 12.0; wob += 0.5)
        {
            for (double rpm = 60.0; rpm <= 120.0; rpm += 5.0)
            {
                var cand = current with { WobTon = wob, Rpm = rpm };
                double r = PredictAll(b, cand).Ann;
                if (r > bestRop) { bestRop = r; bestWob = wob; bestRpm = rpm; }
            }
        }
        double gain = ((bestRop - curRop) / Math.Max(curRop, 1e-6)) * 100.0;
        return new OptimizationResult(bestWob, bestRpm, curRop, bestRop, gain);
    }

    public static string FormatAnnEquation(AnnModel m)
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"ROP_pred = {m.B2:0.0000}");
        for (int k = 0; k < m.HiddenCount; k++)
            sb.Append(CultureInfo.InvariantCulture, $" {(m.W2[k] >= 0 ? "+" : "")}{m.W2[k]:0.0000}*TANH(H{k + 1})");
        sb.AppendLine();
        sb.Append(CultureInfo.InvariantCulture, $"where H_k = b1_k + SUM_j [ W1_(j,k) * (X_j - mu_j) / sd_j ]  (k = 1..{m.HiddenCount})");
        return sb.ToString();
    }

    public static (SweepPoint[] WobSweep, SweepPoint[] RpmSweep) ComputeSensitivities(BenchmarkBundle b, DrillingInterval pt)
    {
        var wobPts = new List<SweepPoint>();
        for (double wob = 2.0; wob <= 16.0; wob += 0.5)
        {
            var p = PredictAll(b, pt with { WobTon = wob });
            wobPts.Add(new SweepPoint(Math.Round(wob, 2), p.Bym, p.Ridge, p.Ann, p.Hybrid));
        }

        var rpmPts = new List<SweepPoint>();
        for (double rpm = 40.0; rpm <= 160.0; rpm += 5.0)
        {
            var p = PredictAll(b, pt with { Rpm = rpm });
            rpmPts.Add(new SweepPoint(Math.Round(rpm, 1), p.Bym, p.Ridge, p.Ann, p.Hybrid));
        }

        return (wobPts.ToArray(), rpmPts.ToArray());
    }

    public static HeatmapGrid ComputeWobRpmHeatmap(BenchmarkBundle b, DrillingInterval pt, FeatureBounds bounds)
    {
        const double maxSafeWobPerIn = 1.35; // ton/in bit-bearing & cutter wear guardrail
        double wobMin = Math.Max(2.0, Math.Floor(bounds.WobTon.Min - 1.0));
        double wobMax = Math.Min(18.0, Math.Ceiling(bounds.WobTon.Max + 1.0));
        double rpmMin = Math.Max(40.0, Math.Floor((bounds.Rpm.Min - 10.0) / 5.0) * 5.0);
        double rpmMax = Math.Min(160.0, Math.Ceiling((bounds.Rpm.Max + 10.0) / 5.0) * 5.0);

        const int steps = 11;
        var wobAxis = new double[steps];
        var rpmAxis = new double[steps];
        for (int i = 0; i < steps; i++)
        {
            wobAxis[i] = Math.Round(wobMin + (wobMax - wobMin) * i / (steps - 1), 2);
            rpmAxis[i] = Math.Round(rpmMin + (rpmMax - rpmMin) * i / (steps - 1), 1);
        }

        var matrix = new double[steps][];
        var safeMask = new bool[steps][];
        double optWob = pt.WobTon, optRpm = pt.Rpm, optRop = double.NegativeInfinity;
        double safeOptWob = pt.WobTon, safeOptRpm = pt.Rpm, safeOptRop = double.NegativeInfinity;

        for (int r = 0; r < steps; r++)
        {
            matrix[r] = new double[steps];
            safeMask[r] = new bool[steps];
            for (int c = 0; c < steps; c++)
            {
                double wob = wobAxis[c];
                double rpm = rpmAxis[r];
                double rop = PredictAll(b, pt with { WobTon = wob, Rpm = rpm }).Hybrid;
                bool inBounds = wob >= bounds.WobTon.Min && wob <= bounds.WobTon.Max &&
                                rpm >= bounds.Rpm.Min && rpm <= bounds.Rpm.Max;
                bool safeIntensity = (wob / Math.Max(pt.HoleSizeIn, 1.0)) <= maxSafeWobPerIn;
                bool safe = inBounds && safeIntensity;

                matrix[r][c] = Math.Round(rop, 3);
                safeMask[r][c] = safe;

                if (rop > optRop) { optRop = rop; optWob = wob; optRpm = rpm; }
                if (safe && rop > safeOptRop) { safeOptRop = rop; safeOptWob = wob; safeOptRpm = rpm; }
            }
        }

        if (double.IsNegativeInfinity(safeOptRop))
        {
            safeOptWob = optWob;
            safeOptRpm = optRpm;
            safeOptRop = optRop;
        }

        return new HeatmapGrid(wobAxis, rpmAxis, matrix, safeMask, optWob, optRpm, optRop, safeOptWob, safeOptRpm, safeOptRop, maxSafeWobPerIn);
    }

    public static string BuildElkatatnyLatex(AnnModel m, int ensembleSize = 3)
    {
        var sb = new StringBuilder();
        sb.AppendLine("\\begin{aligned}");
        sb.Append(CultureInfo.InvariantCulture, $"\\widehat{{\\mathrm{{ROP}}}}_{{\\mathrm{{ANN}}}} &= {m.B2:0.0000}");
        for (int k = 0; k < m.HiddenCount; k++)
        {
            string sign = m.W2[k] >= 0 ? " + " : " - ";
            sb.Append(CultureInfo.InvariantCulture, $"{sign}{Math.Abs(m.W2[k]):0.0000}\\,\\tanh(H_{k + 1})");
        }
        sb.AppendLine(" \\\\[4pt]");

        for (int k = 0; k < m.HiddenCount; k++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"H_{k + 1} &= {m.B1[k]:0.0000}");
            for (int j = 0; j < FeatureLatexSymbols.Length; j++)
            {
                double w = m.W1[j, k];
                string sign = w >= 0 ? " + " : " - ";
                sb.Append(CultureInfo.InvariantCulture, $"{sign}{Math.Abs(w):0.0000}\\,z_{{{FeatureLatexSymbols[j]}}}");
            }
            sb.AppendLine(k < m.HiddenCount - 1 ? " \\\\" : "");
        }
        sb.Append("\\end{aligned}");
        return sb.ToString();
    }

    public static string ExportPredictionsCsv(BenchmarkBundle b)
    {
        var sb = new StringBuilder();
        sb.AppendLine("WellId,BitNo,HoleSize_in,MidDepth_m,Actual_ROP_mh,BYM_Pred,Ridge_Pred,ANN_Pred,Hybrid_Pred");
        foreach (var p in b.OofPoints)
        {
            sb.AppendLine(string.Format(CultureInfo.InvariantCulture,
                "\"{0}\",{1},{2:0.##},{3:0.0},{4:0.0000},{5:0.0000},{6:0.0000},{7:0.0000},{8:0.0000}",
                p.WellId, p.BitNo, p.HoleSizeIn, p.MidDepthM, p.ActualRop, p.BymPred, p.RidgePred, p.AnnPred, p.HybridPred));
        }
        return sb.ToString();
    }

    private static List<FeatureImportanceItem> ComputePermutationImportance(List<AnnModel> ens, double[][] xAll, double[] yAll)
    {
        int n = xAll.Length, d = xAll[0].Length;
        double baseRmse = Eval(yAll, xAll.Select(x => PredictEnsemble(ens, x)).ToArray()).Rmse;
        var deltas = new double[d];
        var rng = new Random(77);
        const int repeats = 5;

        for (int j = 0; j < d; j++)
        {
            double sumDelta = 0.0;
            for (int rep = 0; rep < repeats; rep++)
            {
                var perm = Enumerable.Range(0, n).OrderBy(_ => rng.Next()).ToArray();
                var preds = new double[n];
                for (int i = 0; i < n; i++)
                {
                    var row = (double[])xAll[i].Clone();
                    row[j] = xAll[perm[i]][j];
                    preds[i] = PredictEnsemble(ens, row);
                }
                double rmse = Eval(yAll, preds).Rmse;
                sumDelta += Math.Max(0.0, rmse - baseRmse);
            }
            deltas[j] = sumDelta / repeats;
        }

        double total = Math.Max(deltas.Sum(), 1e-9);
        return Enumerable.Range(0, d)
            .Select(j => new FeatureImportanceItem(
                FeatureNames[j],
                FeatureLabels[j],
                Math.Round(deltas[j], 4),
                Math.Round((deltas[j] / total) * 100.0, 2)))
            .OrderByDescending(x => x.DeltaRmse)
            .ToList();
    }

    public static string ExportMetricsCsv(IReadOnlyList<ModelMetricRow> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Model,RandomCV_R2,RandomCV_RMSE,GroupCV_R2,GroupCV_RMSE,GroupCV_MAE,GroupCV_AAPE_%");
        foreach (var r in rows)
        {
            sb.AppendLine(string.Format(CultureInfo.InvariantCulture,
                "\"{0}\",{1:0.0000},{2:0.0000},{3:0.0000},{4:0.0000},{5:0.0000},{6:0.00}",
                r.ModelName, r.RandomCvR2, r.RandomCvRmse, r.GroupCvR2, r.GroupCvRmse, r.GroupCvMae, r.GroupCvAapePct));
        }
        return sb.ToString();
    }

    public static string ExportWeightsCsv(AnnModel m)
    {
        var sb = new StringBuilder();
        sb.Append("Feature,Mean_mu,Std_sd");
        for (int k = 0; k < m.HiddenCount; k++) sb.Append($",W1_H{k + 1}");
        sb.AppendLine();

        for (int j = 0; j < FeatureNames.Length; j++)
        {
            sb.Append(string.Format(CultureInfo.InvariantCulture, "{0},{1:0.0000},{2:0.0000}", FeatureNames[j], m.Mu[j], m.Sd[j]));
            for (int k = 0; k < m.HiddenCount; k++)
                sb.Append(string.Format(CultureInfo.InvariantCulture, ",{0:0.0000}", m.W1[j, k]));
            sb.AppendLine();
        }
        sb.Append("b1_HiddenBias,,");
        for (int k = 0; k < m.HiddenCount; k++) sb.Append(string.Format(CultureInfo.InvariantCulture, ",{0:0.0000}", m.B1[k]));
        sb.AppendLine();

        sb.Append("W2_OutputWeight,,");
        for (int k = 0; k < m.HiddenCount; k++) sb.Append(string.Format(CultureInfo.InvariantCulture, ",{0:0.0000}", m.W2[k]));
        sb.AppendLine();

        sb.Append(string.Format(CultureInfo.InvariantCulture, "b2_OutputBias,{0:0.0000},", m.B2));
        for (int k = 0; k < m.HiddenCount; k++) sb.Append(',');
        sb.AppendLine();
        return sb.ToString();
    }

    // --- Internal Math Implementations ---
    private static double[] BymVector(DrillingInterval r)
    {
        double dFt = r.MidDepthM * 3.28084;
        return
        [
            1.0,
            (10000.0 - dFt) / 10000.0,
            -(r.MwGcc - 1.0),
            Math.Log(Math.Max(r.WobTon / r.HoleSizeIn, 1e-4)),
            Math.Log(Math.Max(r.Rpm / 60.0, 1e-4)),
            -r.BitCumHr / 50.0,
            Math.Log(Math.Max((r.PpPsi * r.QLmin) / 1e5, 1e-4)),
        ];
    }

    private static double[] FitBym(IReadOnlyList<DrillingInterval> rows)
    {
        var X = rows.Select(BymVector).ToArray();
        var yLog = rows.Select(r => Math.Log(Math.Max(r.RopMh, 1e-3))).ToArray();
        int n = X.Length, p = 7;
        var a = new double[p];
        for (int j = 1; j < p; j++) a[j] = 0.1;

        const double lr = 0.08;
        for (int it = 0; it < 900; it++)
        {
            var g = new double[p];
            for (int i = 0; i < n; i++)
            {
                double pred = 0;
                for (int j = 0; j < p; j++) pred += X[i][j] * a[j];
                double err = pred - yLog[i];
                for (int j = 0; j < p; j++) g[j] += (2.0 / n) * err * X[i][j];
            }
            for (int j = 0; j < p; j++)
            {
                a[j] -= lr * g[j];
                if (j >= 1) a[j] = Math.Clamp(a[j], 0.0, 8.0);
            }
        }
        return a;
    }

    private static double PredictBym(double[] coef, DrillingInterval r)
    {
        var f = BymVector(r);
        double s = 0;
        for (int j = 0; j < f.Length; j++) s += f[j] * coef[j];
        return Math.Exp(Math.Clamp(s, -4.0, 4.0));
    }

    private static (double[] Mu, double[] Sd) FitStandardizer(double[][] X)
    {
        int n = X.Length, d = X[0].Length;
        var mu = new double[d];
        var sd = new double[d];
        for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) mu[j] += X[i][j];
        for (int j = 0; j < d; j++) mu[j] /= n;
        for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) sd[j] += Math.Pow(X[i][j] - mu[j], 2);
        for (int j = 0; j < d; j++)
        {
            sd[j] = Math.Sqrt(sd[j] / n);
            if (sd[j] < 1e-8) sd[j] = 1.0;
        }
        return (mu, sd);
    }

    private static RidgeModel FitRidge(double[][] X, double[] y, double alpha)
    {
        var (mu, sd) = FitStandardizer(X);
        int n = X.Length, d = X[0].Length, p = d + 1;
        var A = new double[p, p];
        var b = new double[p];

        for (int i = 0; i < n; i++)
        {
            var z = new double[p];
            z[0] = 1.0;
            for (int j = 0; j < d; j++) z[j + 1] = (X[i][j] - mu[j]) / sd[j];
            for (int j = 0; j < p; j++)
            {
                b[j] += z[j] * y[i];
                for (int k = 0; k < p; k++) A[j, k] += z[j] * z[k];
            }
        }
        for (int j = 1; j < p; j++) A[j, j] += alpha;
        return new RidgeModel { Weights = SolveLinear(A, b), Mu = mu, Sd = sd };
    }

    private static double[] SolveLinear(double[,] A, double[] b)
    {
        int n = b.Length;
        var M = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) M[i, j] = A[i, j];
            M[i, n] = b[i];
        }
        for (int i = 0; i < n; i++)
        {
            int maxR = i;
            for (int k = i + 1; k < n; k++)
                if (Math.Abs(M[k, i]) > Math.Abs(M[maxR, i])) maxR = k;
            for (int j = i; j <= n; j++) (M[i, j], M[maxR, j]) = (M[maxR, j], M[i, j]);
            double piv = Math.Abs(M[i, i]) > 1e-12 ? M[i, i] : 1e-12;
            for (int j = i; j <= n; j++) M[i, j] /= piv;
            for (int k = 0; k < n; k++)
            {
                if (k == i) continue;
                double f = M[k, i];
                for (int j = i; j <= n; j++) M[k, j] -= f * M[i, j];
            }
        }
        var x = new double[n];
        for (int i = 0; i < n; i++) x[i] = M[i, n];
        return x;
    }

    private static List<AnnModel> FitAnnEnsemble(double[][] X, double[] y, int nHidden, double alpha, int epochs) =>
        [FitAnn(X, y, nHidden, alpha, epochs, 101), FitAnn(X, y, nHidden, alpha, epochs, 202), FitAnn(X, y, nHidden, alpha, epochs, 303)];

    private static double PredictEnsemble(IReadOnlyList<AnnModel> ens, double[] x) =>
        ens.Average(m => m.PredictOne(x));

    private static AnnModel FitAnn(double[][] X, double[] y, int nHidden, double alpha, int epochs, int seed)
    {
        var (mu, sd) = FitStandardizer(X);
        int n = X.Length, d = X[0].Length;
        var Z = new double[n, d];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++) Z[i, j] = (X[i][j] - mu[j]) / sd[j];

        var rng = new Random(seed);
        double RandN()
        {
            double u = Math.Max(1e-7, rng.NextDouble());
            double v = rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v);
        }

        var W1 = new double[d, nHidden];
        var b1 = new double[nHidden];
        var W2 = new double[nHidden];
        for (int j = 0; j < d; j++) for (int k = 0; k < nHidden; k++) W1[j, k] = RandN() * 0.25;
        for (int k = 0; k < nHidden; k++) W2[k] = RandN() * 0.25;
        double b2 = y.Average();

        var mW1 = new double[d, nHidden]; var vW1 = new double[d, nHidden];
        var mb1 = new double[nHidden]; var vb1 = new double[nHidden];
        var mW2 = new double[nHidden]; var vW2 = new double[nHidden];
        double mb2 = 0, vb2 = 0;
        const double lr = 0.03, beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

        var h = new double[nHidden];
        for (int ep = 1; ep <= epochs; ep++)
        {
            var gW1 = new double[d, nHidden];
            var gb1 = new double[nHidden];
            var gW2 = new double[nHidden];
            double gb2 = 0;

            for (int i = 0; i < n; i++)
            {
                double pred = b2;
                for (int k = 0; k < nHidden; k++)
                {
                    double s = b1[k];
                    for (int j = 0; j < d; j++) s += Z[i, j] * W1[j, k];
                    h[k] = Math.Tanh(s);
                    pred += h[k] * W2[k];
                }
                double dpred = (pred - y[i]) / n;
                gb2 += dpred;
                for (int k = 0; k < nHidden; k++)
                {
                    gW2[k] += h[k] * dpred;
                    double dh = dpred * W2[k] * (1.0 - h[k] * h[k]);
                    gb1[k] += dh;
                    for (int j = 0; j < d; j++) gW1[j, k] += Z[i, j] * dh;
                }
            }

            double bc1 = 1.0 - Math.Pow(beta1, ep), bc2 = 1.0 - Math.Pow(beta2, ep);
            for (int k = 0; k < nHidden; k++)
            {
                double gw = gW2[k] + (alpha / n) * W2[k];
                mW2[k] = beta1 * mW2[k] + (1 - beta1) * gw;
                vW2[k] = beta2 * vW2[k] + (1 - beta2) * gw * gw;
                W2[k] -= lr * (mW2[k] / bc1) / (Math.Sqrt(vW2[k] / bc2) + eps);

                mb1[k] = beta1 * mb1[k] + (1 - beta1) * gb1[k];
                vb1[k] = beta2 * vb1[k] + (1 - beta2) * gb1[k] * gb1[k];
                b1[k] -= lr * (mb1[k] / bc1) / (Math.Sqrt(vb1[k] / bc2) + eps);

                for (int j = 0; j < d; j++)
                {
                    double g1 = gW1[j, k] + (alpha / n) * W1[j, k];
                    mW1[j, k] = beta1 * mW1[j, k] + (1 - beta1) * g1;
                    vW1[j, k] = beta2 * vW1[j, k] + (1 - beta2) * g1 * g1;
                    W1[j, k] -= lr * (mW1[j, k] / bc1) / (Math.Sqrt(vW1[j, k] / bc2) + eps);
                }
            }
            mb2 = beta1 * mb2 + (1 - beta1) * gb2;
            vb2 = beta2 * vb2 + (1 - beta2) * gb2 * gb2;
            b2 -= lr * (mb2 / bc1) / (Math.Sqrt(vb2 / bc2) + eps);
        }

        return new AnnModel { W1 = W1, B1 = b1, W2 = W2, B2 = b2, Mu = mu, Sd = sd };
    }

    private static List<int[]> BuildFolds(IReadOnlyList<DrillingInterval> rows, CvMode mode)
    {
        var rng = new Random(42);
        if (mode == CvMode.KFold)
        {
            var idx = Enumerable.Range(0, rows.Count).OrderBy(_ => rng.Next()).ToArray();
            var buckets = Enumerable.Range(0, 5).Select(_ => new List<int>()).ToArray();
            for (int i = 0; i < idx.Length; i++) buckets[i % 5].Add(idx[i]);
            return buckets.Select(b => b.ToArray()).Where(a => a.Length > 0).ToList();
        }

        if (mode == CvMode.BlindWell)
        {
            var wells = rows.Select(r => r.WellId)
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .OrderBy(w => w, StringComparer.OrdinalIgnoreCase)
                .ToArray();
            return wells.Select(w =>
                Enumerable.Range(0, rows.Count)
                    .Where(i => string.Equals(rows[i].WellId, w, StringComparison.OrdinalIgnoreCase))
                    .ToArray())
                .Where(a => a.Length > 0)
                .ToList();
        }

        var keys = rows.Select(r => $"{r.WellId}::{r.BitNo}")
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(_ => rng.Next())
            .ToArray();
        int k = Math.Min(5, keys.Length);
        var keySets = Enumerable.Range(0, k).Select(_ => new HashSet<string>(StringComparer.OrdinalIgnoreCase)).ToArray();
        for (int i = 0; i < keys.Length; i++) keySets[i % k].Add(keys[i]);

        return keySets.Select(ks =>
            Enumerable.Range(0, rows.Count)
                .Where(i => ks.Contains($"{rows[i].WellId}::{rows[i].BitNo}"))
                .ToArray())
            .Where(a => a.Length > 0)
            .ToList();
    }

    private static (double R2, double Rmse, double Mae, double Aape) Eval(double[] yTrue, double[] yPred)
    {
        int n = yTrue.Length;
        double meanY = yTrue.Average(), ssRes = 0, ssTot = 0, mae = 0, aape = 0;
        for (int i = 0; i < n; i++)
        {
            double e = yTrue[i] - yPred[i];
            ssRes += e * e;
            ssTot += Math.Pow(yTrue[i] - meanY, 2);
            mae += Math.Abs(e);
            aape += Math.Abs(e / Math.Max(yTrue[i], 1e-6));
        }
        return (ssTot > 0 ? 1.0 - ssRes / ssTot : 0.0, Math.Sqrt(ssRes / n), mae / n, (aape / n) * 100.0);
    }

    private static double[] AppendScalar(double[] x, double v)
    {
        var arr = new double[x.Length + 1];
        Array.Copy(x, arr, x.Length);
        arr[x.Length] = v;
        return arr;
    }
}
