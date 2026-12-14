using System.Globalization;
using System.IO;
using ClosedXML.Excel;
using KirkukROPStudio.Models;

namespace KirkukROPStudio.Data;

public static class CsvDrillingLoader
{
    public static List<DrillingInterval> Load(string filePath, string defaultWellId = "K-429") =>
        LoadFile(filePath, defaultWellId);

    public static List<DrillingInterval> LoadFile(string filePath, string defaultWellId = "K-429")
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"Drilling data file not found: {filePath}", filePath);

        string ext = Path.GetExtension(filePath).ToLowerInvariant();
        return ext switch
        {
            ".csv" => LoadCsv(filePath, defaultWellId),
            ".xlsx" or ".xlsm" => LoadExcel(filePath, defaultWellId),
            _ => throw new InvalidDataException($"Unsupported file format '{ext}'. Please select a .csv or .xlsx well file.")
        };
    }

    private static List<DrillingInterval> LoadCsv(string csvPath, string defaultWellId)
    {
        var lines = File.ReadAllLines(csvPath)
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .ToList();

        if (lines.Count < 6)
            throw new InvalidDataException("CSV must contain a header row and at least 5 drilling intervals.");

        var headers = SplitCsvLine(lines[0]).Select(NormalizeHeader).ToArray();
        var rows = new List<string[]>(lines.Count - 1);
        for (int r = 1; r < lines.Count; r++)
            rows.Add(SplitCsvLine(lines[r]));

        return ParseTable(headers, rows, defaultWellId);
    }

    private static List<DrillingInterval> LoadExcel(string xlsxPath, string defaultWellId)
    {
        using var wb = new XLWorkbook(xlsxPath);
        var ws = wb.Worksheets.FirstOrDefault(s => s.RangeUsed() is not null)
            ?? throw new InvalidDataException("Excel workbook contains no populated worksheets.");

        var range = ws.RangeUsed()!;
        int rowCount = range.RowCount();
        int colCount = range.ColumnCount();
        if (rowCount < 6)
            throw new InvalidDataException("Excel sheet must contain a header row and at least 5 drilling intervals.");

        // Locate header row (first row containing depth/wob/rpm-like column names)
        int headerRowIdx = 1;
        string[]? headers = null;
        for (int r = 1; r <= Math.Min(10, rowCount); r++)
        {
            var candidate = new string[colCount];
            for (int c = 1; c <= colCount; c++)
                candidate[c - 1] = NormalizeHeader(range.Cell(r, c).GetFormattedString());

            if (candidate.Any(h => h is "wob_ton" or "wob" or "rpm" or "rpm_total"))
            {
                headerRowIdx = r;
                headers = candidate;
                break;
            }
        }

        if (headers is null)
            throw new InvalidDataException("Could not find a valid drilling header row (WOB, RPM, Depth, etc.) in the Excel sheet.");

        var rows = new List<string[]>(rowCount - headerRowIdx);
        for (int r = headerRowIdx + 1; r <= rowCount; r++)
        {
            var cells = new string[colCount];
            bool anyNonEmpty = false;
            for (int c = 1; c <= colCount; c++)
            {
                var cell = range.Cell(r, c);
                string val = cell.DataType == XLDataType.Number
                    ? cell.GetDouble().ToString(CultureInfo.InvariantCulture)
                    : cell.GetFormattedString().Trim();
                cells[c - 1] = val;
                if (!string.IsNullOrEmpty(val)) anyNonEmpty = true;
            }
            if (anyNonEmpty) rows.Add(cells);
        }

        return ParseTable(headers, rows, defaultWellId);
    }

    private static List<DrillingInterval> ParseTable(string[] headers, List<string[]> tableRows, string defaultWellId)
    {
        int Col(params string[] aliases)
        {
            foreach (var alias in aliases)
            {
                var idx = Array.IndexOf(headers, alias);
                if (idx >= 0) return idx;
            }
            return -1;
        }

        int iWell = Col("well_id", "well", "well_name");
        int iDay = Col("day", "day_no");
        int iHole = Col("hole_size_in", "hole_size", "bit_dia", "bit_size_in", "bit_size");
        int iBit = Col("bit_no", "bit", "bit_run");
        int iFrom = Col("depth_from_m", "depth_from", "from_m", "from");
        int iTo = Col("depth_to_m", "depth_to", "to_m", "to");
        int iHr = Col("drill_hr", "drill_time_h", "hours", "drilling_hr");
        int iWob = Col("wob_ton", "wob", "wob_t");
        int iRpm = Col("rpm", "rpm_total", "bit_rpm");
        int iPp = Col("pp_psi", "spp", "spp_psi", "pump_press_psi", "pump_pressure");
        int iQ = Col("q_lmin", "flow_in", "flow_rate_l_min", "flow_rate");
        int iMw = Col("mw_gcc", "mud_wt", "mud_weight", "mw");
        int iBlind = Col("blind_drilling", "blind_drill", "blind");

        var missing = new List<string>();
        if (iHole < 0) missing.Add("hole_size_in");
        if (iFrom < 0) missing.Add("depth_from_m");
        if (iTo < 0) missing.Add("depth_to_m");
        if (iHr < 0) missing.Add("drill_hr");
        if (iWob < 0) missing.Add("wob_ton");
        if (iRpm < 0) missing.Add("rpm");
        if (iPp < 0) missing.Add("pp_psi");
        if (iQ < 0) missing.Add("q_lmin");
        if (iMw < 0) missing.Add("mw_gcc");

        if (missing.Count > 0)
            throw new InvalidDataException($"Missing required drilling column(s): {string.Join(", ", missing)}.");

        var raw = new List<(string Well, int Day, double Hole, int Bit, double DFrom, double DTo, double Hr,
            double Wob, double Rpm, double Pp, double Q, double Mw, int Blind)>();

        for (int r = 0; r < tableRows.Count; r++)
        {
            var c = tableRows[r];
            if (c.Length < headers.Length) continue;

            if (!TryD(c[iHole], out var hole) || !TryD(c[iFrom], out var dFrom) ||
                !TryD(c[iTo], out var dTo) || !TryD(c[iHr], out var hr) ||
                !TryD(c[iWob], out var wob) || !TryD(c[iRpm], out var rpm) ||
                !TryD(c[iPp], out var pp) || !TryD(c[iQ], out var q) || !TryD(c[iMw], out var mw))
                continue;

            if (!(dTo > dFrom && hr > 0 && wob > 0 && rpm > 0 && pp > 0 && q > 0 && mw > 0.7))
                continue;

            double rop = (dTo - dFrom) / hr;
            if (!(rop > 0 && rop < 100.0)) continue;

            string well = iWell >= 0 && !string.IsNullOrWhiteSpace(c[iWell]) ? c[iWell].Trim() : defaultWellId;
            int day = iDay >= 0 && TryI(c[iDay], out var dv) ? dv : r + 1;
            int bit = iBit >= 0 && TryI(c[iBit], out var bv) ? bv : 1;
            int blind = iBlind >= 0 && TryI(c[iBlind], out var blv) && blv == 1 ? 1 : 0;

            raw.Add((well, day, hole, bit, dFrom, dTo, hr, wob, rpm, pp, q, mw, blind));
        }

        if (raw.Count < 10)
            throw new InvalidDataException($"Fewer than 10 valid on-bottom intervals remained after filtering (found {raw.Count}).");

        return RecomputeBitHours(raw.Select(x => new DrillingInterval(
            x.Well, x.Day, x.Hole, x.Bit, x.DFrom, x.DTo, x.Hr,
            x.Wob, x.Rpm, x.Pp, x.Q, x.Mw, x.Blind, 0.0)));
    }

    public static List<DrillingInterval> RecomputeBitHours(IEnumerable<DrillingInterval> intervals)
    {
        var cum = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        var result = new List<DrillingInterval>();
        foreach (var row in intervals)
        {
            string key = $"{row.WellId}::{row.BitNo}";
            cum.TryGetValue(key, out double prev);
            double midHr = prev + 0.5 * row.DrillHr;
            cum[key] = prev + row.DrillHr;
            result.Add(row with { BitCumHr = midHr });
        }
        return result;
    }

    public static FeatureBounds ComputeBounds(IReadOnlyList<DrillingInterval> rows)
    {
        if (rows.Count == 0)
            throw new ArgumentException("Cannot compute bounds on an empty dataset.");

        return new FeatureBounds(
            new ParamBound(rows.Min(r => r.MidDepthM), rows.Max(r => r.MidDepthM)),
            new ParamBound(rows.Min(r => r.HoleSizeIn), rows.Max(r => r.HoleSizeIn)),
            new ParamBound(rows.Min(r => r.WobTon), rows.Max(r => r.WobTon)),
            new ParamBound(rows.Min(r => r.Rpm), rows.Max(r => r.Rpm)),
            new ParamBound(rows.Min(r => r.PpPsi), rows.Max(r => r.PpPsi)),
            new ParamBound(rows.Min(r => r.QLmin), rows.Max(r => r.QLmin)),
            new ParamBound(rows.Min(r => r.MwGcc), rows.Max(r => r.MwGcc)),
            new ParamBound(rows.Min(r => r.BitCumHr), rows.Max(r => r.BitCumHr)));
    }

    private static string NormalizeHeader(string raw) =>
        raw.Trim().Trim('\ufeff', '"').ToLowerInvariant().Replace(' ', '_');

    private static string[] SplitCsvLine(string line)
    {
        var list = new List<string>();
        bool inQuotes = false;
        var cur = new System.Text.StringBuilder();
        foreach (char ch in line)
        {
            if (ch == '"') { inQuotes = !inQuotes; continue; }
            if (ch == ',' && !inQuotes) { list.Add(cur.ToString().Trim()); cur.Clear(); continue; }
            cur.Append(ch);
        }
        list.Add(cur.ToString().Trim());
        return list.ToArray();
    }

    private static bool TryD(string s, out double v) =>
        double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out v);

    private static bool TryI(string s, out int v)
    {
        if (int.TryParse(s.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out v)) return true;
        if (double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double d))
        {
            v = (int)Math.Round(d);
            return true;
        }
        v = 0;
        return false;
    }
}
