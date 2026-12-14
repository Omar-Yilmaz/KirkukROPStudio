using System.Diagnostics;
using System.IO;
using ClosedXML.Excel;
using KirkukROPStudio.Data;
using KirkukROPStudio.Engine;
using KirkukROPStudio.Models;
using Xunit;

namespace KirkukROPStudio.Tests;

public sealed class EngineVerificationTests
{
    private static string K429CsvPath =>
        Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "Data", "k429_drilling_data.csv"));

    [Fact]
    public void K429_CsvLoads84CleanRows_AndComputesBounds()
    {
        var rows = CsvDrillingLoader.LoadFile(K429CsvPath, "K-429");
        Assert.Equal(84, rows.Count);
        Assert.Equal(1478.0, rows.Max(r => r.DepthToM), precision: 1);

        var bounds = CsvDrillingLoader.ComputeBounds(rows);
        Assert.True(bounds.WobTon.Max > bounds.WobTon.Min);
        Assert.True(bounds.Rpm.Max > bounds.Rpm.Min);
    }

    [Fact]
    public void ClosedXml_ExcelLoader_ParsesValidDrillingSheet()
    {
        var rows = CsvDrillingLoader.LoadFile(K429CsvPath, "K-429");
        string tmpXlsx = Path.Combine(Path.GetTempPath(), $"k429_test_{Guid.NewGuid():N}.xlsx");
        try
        {
            using (var wb = new XLWorkbook())
            {
                var ws = wb.AddWorksheet("K-430");
                string[] headers = ["well_id", "day", "hole_size_in", "bit_no", "depth_from_m", "depth_to_m", "drill_hr", "wob_ton", "rpm", "pp_psi", "q_lmin", "mw_gcc", "blind_drilling"];
                for (int c = 0; c < headers.Length; c++) ws.Cell(1, c + 1).Value = headers[c];
                for (int r = 0; r < 20; r++)
                {
                    var d = rows[r];
                    ws.Cell(r + 2, 1).Value = "K-430";
                    ws.Cell(r + 2, 2).Value = d.Day;
                    ws.Cell(r + 2, 3).Value = d.HoleSizeIn;
                    ws.Cell(r + 2, 4).Value = d.BitNo;
                    ws.Cell(r + 2, 5).Value = d.DepthFromM;
                    ws.Cell(r + 2, 6).Value = d.DepthToM;
                    ws.Cell(r + 2, 7).Value = d.DrillHr;
                    ws.Cell(r + 2, 8).Value = d.WobTon;
                    ws.Cell(r + 2, 9).Value = d.Rpm;
                    ws.Cell(r + 2, 10).Value = d.PpPsi;
                    ws.Cell(r + 2, 11).Value = d.QLmin;
                    ws.Cell(r + 2, 12).Value = d.MwGcc;
                    ws.Cell(r + 2, 13).Value = d.BlindDrilling;
                }
                wb.SaveAs(tmpXlsx);
            }

            var loaded = CsvDrillingLoader.LoadFile(tmpXlsx, "K-430");
            Assert.Equal(20, loaded.Count);
            Assert.All(loaded, x => Assert.Equal("K-430", x.WellId));
        }
        finally
        {
            if (File.Exists(tmpXlsx)) File.Delete(tmpXlsx);
        }
    }

    [Fact]
    public void BitGroupCv_CompletesWithFiniteMetrics_AndFastPrediction()
    {
        var rows = CsvDrillingLoader.LoadFile(K429CsvPath, "K-429");
        var bounds = CsvDrillingLoader.ComputeBounds(rows);
        var bundle = RopMlEngine.TrainAndBenchmark(rows, nHidden: 4, alpha: 8.0, epochs: 500, cvMode: CvMode.BitGroup);

        Assert.Equal(4, bundle.Metrics.Count);
        Assert.Equal(84, bundle.OofPoints.Count);
        Assert.Equal(9, bundle.FeatureImportance.Count);
        Assert.Contains("\\tanh(H_1)", bundle.ElkatatnyLatex);

        foreach (var m in bundle.Metrics)
        {
            Assert.True(double.IsFinite(m.GroupCvR2), $"{m.ModelName} R2 not finite");
            Assert.True(double.IsFinite(m.GroupCvRmse) && m.GroupCvRmse > 0, $"{m.ModelName} RMSE invalid");
            Assert.True(double.IsFinite(m.GroupCvMae) && m.GroupCvMae > 0, $"{m.ModelName} MAE invalid");
            Assert.True(double.IsFinite(m.GroupCvAapePct) && m.GroupCvAapePct > 0, $"{m.ModelName} AAPE invalid");
        }

        // Warm-up + timed live prediction check (< 50 ms)
        var pt = rows[40];
        _ = RopMlEngine.PredictAll(bundle, pt);
        var sw = Stopwatch.StartNew();
        var pred = RopMlEngine.PredictAll(bundle, pt);
        sw.Stop();

        Assert.True(sw.Elapsed.TotalMilliseconds < 50.0, $"Prediction took {sw.Elapsed.TotalMilliseconds:0.2} ms (limit <50 ms)");
        Assert.True(pred.Hybrid > 0 && double.IsFinite(pred.Hybrid));

        var heatmap = RopMlEngine.ComputeWobRpmHeatmap(bundle, pt, bounds);
        Assert.Equal(11, heatmap.WobAxis.Length);
        Assert.Equal(11, heatmap.RpmAxis.Length);
        Assert.True(heatmap.SafeOptRop > 0);
    }

    [Fact]
    public void BlindWellCv_BlocksSingleWell_AndSucceedsWithTwoWells()
    {
        var rows = CsvDrillingLoader.LoadFile(K429CsvPath, "K-429");
        Assert.Throws<InvalidOperationException>(() =>
            RopMlEngine.TrainAndBenchmark(rows, cvMode: CvMode.BlindWell));

        var twoWells = rows.Take(42).Select(r => r with { WellId = "K-429" })
            .Concat(rows.Skip(42).Select(r => r with { WellId = "K-430" }))
            .ToList();

        var bundle = RopMlEngine.TrainAndBenchmark(twoWells, nHidden: 4, alpha: 8.0, epochs: 300, cvMode: CvMode.BlindWell);
        Assert.True(bundle.IsMultiWellBlindCv);
        Assert.Equal(2, bundle.DistinctWells);
        Assert.All(bundle.Metrics, m => Assert.True(double.IsFinite(m.GroupCvR2)));
    }
}
