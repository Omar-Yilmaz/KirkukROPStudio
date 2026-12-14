namespace KirkukROPStudio.Models;

public enum CvMode
{
    BitGroup = 0,
    KFold = 1,
    BlindWell = 2
}

public sealed record DrillingInterval(
    string WellId,
    int Day,
    double HoleSizeIn,
    int BitNo,
    double DepthFromM,
    double DepthToM,
    double DrillHr,
    double WobTon,
    double Rpm,
    double PpPsi,
    double QLmin,
    double MwGcc,
    int BlindDrilling,
    double BitCumHr)
{
    public double DeltaM => DepthToM - DepthFromM;
    public double MidDepthM => 0.5 * (DepthFromM + DepthToM);
    public double RopMh => DeltaM / DrillHr;
    public double WobPerIn => WobTon / HoleSizeIn;
    public double Hhp => (PpPsi * (QLmin * 0.264172)) / 1714.0;
}

public sealed record ModelMetricRow(
    string ModelName,
    double RandomCvR2,
    double RandomCvRmse,
    double GroupCvR2,
    double GroupCvRmse,
    double GroupCvMae,
    double GroupCvAapePct);

public sealed record GlossaryEntry(
    string Term,
    string Category,
    string EnglishDefinition,
    string ArabicDefinition);

public sealed record OptimizationResult(
    double OptimalWobTon,
    double OptimalRpm,
    double CurrentRopMh,
    double PredictedRopMh,
    double GainPercent);

public sealed record ParamBound(double Min, double Max);

public sealed record FeatureBounds(
    ParamBound DepthM,
    ParamBound HoleSizeIn,
    ParamBound WobTon,
    ParamBound Rpm,
    ParamBound PpPsi,
    ParamBound QLmin,
    ParamBound MwGcc,
    ParamBound BitCumHr);

public sealed record OofPoint(
    int Index,
    string WellId,
    double HoleSizeIn,
    int BitNo,
    double MidDepthM,
    double ActualRop,
    double BymPred,
    double RidgePred,
    double AnnPred,
    double HybridPred);

public sealed record FeatureImportanceItem(
    string Feature,
    string Label,
    double DeltaRmse,
    double RelativePct);

public sealed record SweepPoint(
    double X,
    double Bym,
    double Ridge,
    double Ann,
    double Hybrid);

public sealed record HeatmapGrid(
    double[] WobAxis,
    double[] RpmAxis,
    double[][] RopMatrix,
    bool[][] SafeMask,
    double OptWob,
    double OptRpm,
    double OptRop,
    double SafeOptWob,
    double SafeOptRpm,
    double SafeOptRop,
    double MaxSafeWobPerIn);
