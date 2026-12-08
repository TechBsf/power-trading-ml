"""Command line entry point: `ptml run --start 2019-01-01 --test-start 2024-01-01`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import score, score_probabilistic, walk_forward
from .battery import Battery, backtest_strategy, risk_report
from .data import load_dataset, synthetic_dataset


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ptml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="fetch data, backtest forecasts and battery strategy")
    r.add_argument("--start", default="2019-01-01")
    r.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    r.add_argument("--test-start", default="2024-01-01")
    r.add_argument("--models", default="lear,lgbm,mlp")
    r.add_argument("--synthetic", action="store_true", help="offline demo on synthetic data")
    r.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    df = synthetic_dataset() if a.synthetic else load_dataset(a.start, a.end)
    pred = walk_forward(df, a.test_start, models=tuple(a.models.split(",")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / "predictions.parquet")

    point = score(pred)
    prob = score_probabilistic(pred) if "q10" in pred else {}
    bat = Battery()
    pnl = {"perfect_foresight": backtest_strategy(pred["price"], pred["price"], bat)}
    for name in ("naive", "lgbm", "ensemble"):
        if name in pred:
            pnl[name] = backtest_strategy(pred["price"], pred[name], bat)
    trading = {k: risk_report(v, pnl["perfect_foresight"]) for k, v in pnl.items()}
    pd.DataFrame(pnl).to_csv(out / "battery_daily_pnl.csv")

    point.round(4).to_csv(out / "point_metrics.csv")
    summary = {
        "data": {"start": str(pred.index.min()), "end": str(pred.index.max()),
                 "hours": int(len(pred))},
        "point": point.round(4).to_dict(orient="index"),
        "probabilistic": prob,
        "battery": {"spec": bat.__dict__, "strategies": trading},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(point.round(3).to_string())
    print(json.dumps({"probabilistic": prob, "battery": trading}, indent=2, default=float))


if __name__ == "__main__":
    main()
