"""Plot per-HAC and per-db_id distributions for a merged multi-seed sample.

The merged parquet does not carry a HAC column, so heavy atom counts are
computed from SMILES on a random subsample (fast and representative for 20M
rows). The db_id distribution is computed on the full file.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


# SMILES atom-token regex:
#   - bracket atoms  \[[^\]]+\]  (each counts as 1 heavy atom unless the bracket
#     is a standalone hydrogen like [H] or [2H]; we filter those explicitly)
#   - two-letter organic outside brackets: Cl, Br
#   - single-letter organic subset (upper): B C N O S P F I
#   - aromatic lowercase:                   b c n o s p
_ATOM_RE = re.compile(
	r"\[(?P<brk>[^\]]+)\]"           # bracket atom
	r"|(?P<two>Cl|Br)"               # two-letter organic
	r"|(?P<up>[BCNOPSFI])"           # uppercase organic subset
	r"|(?P<lo>[bcnops])"             # aromatic
)
_BRK_H_RE = re.compile(r"^(?:\d*)H\d*[+-]?\d*$")  # [H], [2H], [H+], etc.


def heavy_atom_count(smiles: str) -> int:
	n = 0
	for m in _ATOM_RE.finditer(smiles):
		brk = m.group("brk")
		if brk is not None:
			# Skip explicit hydrogens like [H], [2H], [H+].
			if _BRK_H_RE.match(brk):
				continue
			n += 1
		else:
			n += 1
	return n


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--input", required=True,
					help="Sampled parquet file to plot")
	ap.add_argument("--output", default="sample_distributions.png",
					help="Output figure path")
	ap.add_argument("--hac-subsample", type=int, default=200_000)
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	input_path = Path(args.input)
	print(f"Input: {input_path}")

	# --- db_id distribution: full file ---
	tbl = pq.read_table(str(input_path), columns=["db_id"])
	db_series = tbl.column("db_id").to_pandas()
	db_counts = db_series.value_counts().sort_values(ascending=False)
	total_rows = int(db_counts.sum())
	print(f"Total rows: {total_rows:,}")
	print(f"Unique db_id: {len(db_counts)}")

	# --- HAC distribution: subsample SMILES ---
	smi_tbl = pq.read_table(str(input_path), columns=["SMILES"])
	smi = smi_tbl.column("SMILES").to_pandas().to_numpy()
	rng = np.random.default_rng(args.seed)
	n_sub = min(args.hac_subsample, len(smi))
	idx = rng.choice(len(smi), size=n_sub, replace=False)
	sub = smi[idx]
	print(f"Computing HAC on {n_sub:,} subsampled SMILES...")
	hac = np.fromiter(
		(heavy_atom_count(str(s)) for s in sub),
		dtype=np.int32,
		count=n_sub,
	)
	hac = hac[hac > 0]
	unique, counts = np.unique(hac, return_counts=True)

	# --- plot ---
	fig, axes = plt.subplots(1, 2, figsize=(16, 5))

	ax = axes[0]
	ax.bar(unique, counts, width=0.9, color="steelblue", edgecolor="black", linewidth=0.3)
	ax.set_xlabel("Heavy atom count (HAC)")
	ax.set_ylabel(f"Molecules (out of {n_sub:,} subsample)")
	ax.set_title(f"HAC distribution — {input_path.name}\n(subsample of {n_sub:,} / {total_rows:,})")
	ax.grid(axis="y", alpha=0.3)

	ax = axes[1]
	top_n = min(30, len(db_counts))
	top = db_counts.head(top_n)
	ax.barh(range(len(top))[::-1], top.values, color="darkorange", edgecolor="black", linewidth=0.3)
	ax.set_yticks(range(len(top))[::-1])
	ax.set_yticklabels(top.index)
	ax.set_xlabel("Molecules (full sample)")
	ax.set_title(f"Top {top_n} db_id — total {total_rows:,} rows, {len(db_counts)} db_ids")
	ax.grid(axis="x", alpha=0.3)

	plt.tight_layout()
	fig.savefig(args.output, dpi=150)
	print(f"Saved plot to {args.output}")

	# Print textual summary too.
	print("\n=== HAC summary (subsample) ===")
	for u, c in zip(unique, counts):
		print(f"HAC {u:3d}: {c:>8,}  ({c / n_sub * 100:5.2f}%)")
	print("\n=== Top 20 db_id (full sample) ===")
	print(db_counts.head(20).to_string())


if __name__ == "__main__":
	main()
