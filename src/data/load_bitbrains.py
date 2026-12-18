from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FREQ = "5min"

COLUMN_MAP = {
    "Timestamp [ms]": "timestamp",
    "CPU cores": "cpu_cores",
    "CPU capacity provisioned [MHZ]": "cpu_capacity_mhz",
    "CPU usage [MHZ]": "cpu_usage_mhz",
    "CPU usage [%]": "cpu_usage_pct",
    "Memory capacity provisioned [KB]": "mem_capacity_kb",
    "Memory usage [KB]": "mem_usage_kb",
    "Disk read throughput [KB/s]": "disk_read_kbs",
    "Disk write throughput [KB/s]": "disk_write_kbs",
    "Network received throughput [KB/s]": "net_rx_kbs",
    "Network transmitted throughput [KB/s]": "net_tx_kbs",
}

SUM_COLUMNS = [
    "cpu_capacity_mhz", "cpu_usage_mhz", "mem_capacity_kb", "mem_usage_kb",
    "disk_read_kbs", "disk_write_kbs", "net_rx_kbs", "net_tx_kbs",
]


def read_vm(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r";\s*", engine="python")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMN_MAP)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    return df


def time_bounds(files: list[Path]) -> tuple[pd.Timestamp, pd.Timestamp]:
    low, high = None, None
    for path in files:
        timestamps = pd.read_csv(path, sep=r";\s*", engine="python", usecols=[0]).iloc[:, 0]
        low = timestamps.min() if low is None else min(low, timestamps.min())
        high = timestamps.max() if high is None else max(high, timestamps.max())
    return pd.to_datetime(low, unit="s"), pd.to_datetime(high, unit="s")


def to_grid(df: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    out = df.resample(FREQ).mean().reindex(grid)
    return out.interpolate(limit=3, limit_area="inside")


def repair_monitoring_gaps(cluster: pd.DataFrame, max_drop: float = 0.05) -> pd.Series:
    baseline = cluster["reporting_vms"].rolling(13, center=True, min_periods=1).median()
    gaps = cluster["reporting_vms"] < (1 - max_drop) * baseline
    metrics = [c for c in cluster.columns if c not in ("reporting_vms", "running_vms")]
    cluster.loc[gaps, metrics] = np.nan
    cluster[metrics] = cluster[metrics].interpolate(limit_area="inside")
    return gaps


def build(raw_dir: Path, out_dir: Path) -> None:
    files = sorted(raw_dir.glob("*.csv"), key=lambda p: int(p.stem))
    print(f"Знайдено файлів: {len(files)}")

    start, end = time_bounds(files)
    grid = pd.date_range(start.floor(FREQ), end.floor(FREQ), freq=FREQ)

    totals = pd.DataFrame(0.0, index=grid, columns=SUM_COLUMNS)
    reporting_vms = pd.Series(0, index=grid)
    running_vms = pd.Series(0, index=grid)
    cpu_pct = np.full((len(files), len(grid)), np.nan, dtype=np.float32)
    mem_kb = np.full((len(files), len(grid)), np.nan, dtype=np.float32)
    vm_info = []

    for i, path in enumerate(files):
        raw = read_vm(path)
        vm = to_grid(raw, grid)
        present = vm["cpu_usage_mhz"].notna()
        running = vm["cpu_cores"] > 0
        on = raw[raw["cpu_cores"] > 0]
        totals += vm[SUM_COLUMNS].fillna(0.0)
        reporting_vms += present.astype(int)
        running_vms += running.astype(int)
        cpu_pct[i] = vm["cpu_usage_pct"].to_numpy(dtype=np.float32)
        mem_kb[i] = vm["mem_usage_kb"].to_numpy(dtype=np.float32)
        vm_info.append({
            "vm_id": int(path.stem),
            "n_raw_points": len(raw),
            "reporting_share": float(present.mean()),
            "running_share": float(running.sum() / max(present.sum(), 1)),
            "cpu_cores": float(on["cpu_cores"].median()) if len(on) else 0.0,
            "cpu_mean_pct": float(on["cpu_usage_pct"].mean()) if len(on) else 0.0,
            "cpu_std_pct": float(on["cpu_usage_pct"].std()) if len(on) > 1 else 0.0,
            "cpu_p95_pct": float(on["cpu_usage_pct"].quantile(0.95)) if len(on) else 0.0,
            "mem_capacity_gb": float(on["mem_capacity_kb"].median() / 2**20) if len(on) else 0.0,
        })
        if (i + 1) % 250 == 0:
            print(f"  оброблено {i + 1}/{len(files)}")

    cluster = pd.DataFrame(index=grid)
    cluster.index.name = "timestamp"
    cluster["cpu_usage_ghz"] = totals["cpu_usage_mhz"] / 1000
    cluster["cpu_capacity_ghz"] = totals["cpu_capacity_mhz"] / 1000
    cluster["cpu_util_pct"] = 100 * totals["cpu_usage_mhz"] / totals["cpu_capacity_mhz"]
    cluster["mem_usage_gb"] = totals["mem_usage_kb"] / 2**20
    cluster["mem_capacity_gb"] = totals["mem_capacity_kb"] / 2**20
    cluster["mem_util_pct"] = 100 * totals["mem_usage_kb"] / totals["mem_capacity_kb"]
    cluster["net_rx_mbs"] = totals["net_rx_kbs"] / 1024
    cluster["net_tx_mbs"] = totals["net_tx_kbs"] / 1024
    cluster["net_total_mbs"] = cluster["net_rx_mbs"] + cluster["net_tx_mbs"]
    cluster["disk_total_mbs"] = (totals["disk_read_kbs"] + totals["disk_write_kbs"]) / 1024
    cluster["reporting_vms"] = reporting_vms
    cluster["running_vms"] = running_vms

    gaps = repair_monitoring_gaps(cluster)
    cluster["imputed"] = gaps.astype(int)
    for ts in cluster.index[gaps]:
        print(f"  збій моніторингу {ts}: звітувало {reporting_vms[ts]} VM, значення відновлено")

    out_dir.mkdir(parents=True, exist_ok=True)
    cluster.to_csv(out_dir / "cluster_5min.csv")
    pd.DataFrame(vm_info).to_csv(out_dir / "vm_summary.csv", index=False)
    np.savez_compressed(
        out_dir / "vm_matrix.npz",
        cpu_pct=cpu_pct, mem_kb=mem_kb,
        vm_ids=np.array([int(p.stem) for p in files]),
        timestamps=grid.astype("int64").to_numpy(),
    )
    print(f"Готово: {len(grid)} точок, {grid[0]} — {grid[-1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/fastStorage/2013-8"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    build(args.raw, args.out)


if __name__ == "__main__":
    main()
