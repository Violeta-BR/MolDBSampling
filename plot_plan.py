#!/usr/bin/env python3
"""Visualise planned HAC sampling as stacked density bars."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd

OTHER_LABEL = "Other (rest)"


def load_plan(path: Path) -> Dict[str, object]:
	"""Return sampling plan contents from JSON."""

	with path.open("r", encoding="utf-8") as fh:
		return json.load(fh)


def extract_plan_records(plan: Dict[str, object]) -> pd.DataFrame:
	"""Convert plan breakdown into per-HAC, per-db rows."""

	records: List[Dict[str, object]] = []
	details = plan.get("hac_details", {}) or {}
	for hac_key, info in details.items():
		try:
			hac = int(hac_key)
		except ValueError:
			continue
		breakdown = info.get("db_breakdown", {}) or {}
		if breakdown:
			for db, stats in breakdown.items():
				count = (
					stats.get("target_samples")
					or stats.get("samples")
					or stats.get("count")
				)
				if not count:
					continue
				records.append({"hac": hac, "db": str(db), "count": int(count)})
		else:
			total = info.get("target_samples") or info.get("total_rows")
			if total:
				records.append({"hac": hac, "db": "TOTAL", "count": int(total)})

	if not records:
		overview = plan.get("hac_overview", {}) or {}
		for hac_key, info in overview.items():
			try:
				hac = int(hac_key)
			except ValueError:
				continue
			total = info.get("target_samples") or info.get("total_rows")
			if not total:
				continue
			records.append({"hac": hac, "db": "TOTAL", "count": int(total)})

	return pd.DataFrame.from_records(records)


def build_dataset(df: pd.DataFrame, top_n: int | None) -> pd.DataFrame:
	"""Return pivot by HAC with optional top-N collapsing (<=0 keeps all)."""

	if df.empty:
		return pd.DataFrame()
	totals = df.groupby("db")["count"].sum().sort_values(ascending=False)
	use_projection = top_n is not None and top_n > 0 and top_n < len(totals)
	if use_projection:
		top_databases = totals.head(top_n).index.tolist()

		def project_db(db: str) -> str:
			label = str(db)
			return label if label in top_databases else OTHER_LABEL

	else:

		def project_db(db: str) -> str:
			return str(db)

	projected = df.assign(db=df["db"].map(project_db))
	pivot = projected.pivot_table(index="hac", columns="db", values="count", aggfunc="sum", fill_value=0)
	pivot.sort_index(inplace=True)
	pivot.index = pivot.index.astype(int)
	return pivot


def plot_stacked_density(pivot: pd.DataFrame, output: Path) -> None:
	"""Render stacked bars where total height encodes HAC density."""

	if pivot.empty:
		raise RuntimeError("No plan data available for plotting")
	global_total = pivot.values.sum()
	if global_total == 0:
		raise RuntimeError("Plan target counts are all zero")
	shares = pivot.div(global_total)
	cumulative = pd.DataFrame(index=shares.index)
	cumulative["base"] = 0.0
	colors = plt.get_cmap("tab20")
	fig, ax = plt.subplots(figsize=(14, 6))
	n_db = shares.shape[1]
	hac_axis = shares.index.to_numpy(dtype=int)
	for idx, column in enumerate(shares.columns):
		bottom = cumulative["base"].to_numpy()
		values = shares[column].to_numpy()
		ax.bar(hac_axis, values, bottom=bottom, label=column, color=colors(idx % 20))
		cumulative["base"] += values
	ax.set_xlabel("HAC")
	ax.set_ylabel("Planned density (fraction of total)")
	ax.set_title("Planned HAC sampling composition")
	ax.set_xticks(hac_axis)
	ax.set_xticklabels(hac_axis, rotation=90)
	if len(shares.index) > 24:
		for label in ax.get_xticklabels()[::2]:
			label.set_visible(False)
	ax.legend(loc="upper right", ncol=min(4, n_db))
	ax.margins(x=0.01)
	fig.tight_layout()
	output.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output, dpi=300)
	plt.close(fig)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Plot planned HAC density and DB composition")
	parser.add_argument("plan", type=Path, help="Path to sampling plan JSON")
	parser.add_argument(
		"--top-n",
		type=int,
		default=10,
		help="Number of databases to show individually (pass 0 to show all; default: 10)",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=Path("hac_plan_density.png"),
		help="File path for the resulting plot (default: hac_plan_density.png)",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	plan = load_plan(args.plan)
	df = extract_plan_records(plan)
	pivot = build_dataset(df, args.top_n)
	plot_stacked_density(pivot, args.output)


if __name__ == "__main__":
	main()
