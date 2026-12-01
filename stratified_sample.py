#!/usr/bin/env python3
"""Plan and execute stratified sampling from a very large molecular library.

This module provides two subcommands:

* plan:   Inspect the parquet shards for the requested HAC range and build a
		  sampling plan that allocates a global number of samples both per HAC
		  and per source database (``db_id``) while preserving the HAC
		  distribution and guaranteeing a configurable minimum per source.

* sample: Consume a previously generated plan and materialise the sampled
		  molecules for one or more HACs. The sampling keeps the ``db_id``
		  representation by drawing the exact number of rows assigned in the
		  plan using chunked processing to avoid loading the entire HAC in
		  memory.

The workflow is therefore:

1. Run the plan stage once to create ``sampling_plan.json``.
2. Launch the sampling stage (potentially via an array job) to create the
   actual sampled parquet files, one per HAC.

Example:

	python stratified_sample.py plan \
		--data-root /path/to/library/cleaned \
		--hac-min 8 --hac-max 55 \
		--total-samples 15000000 \
		--output sampling_plan.json

	python stratified_sample.py sample \
		--plan sampling_plan.json \
		--hac 8 \
		--output-dir sampled/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
	"""Configure root logger according to the verbosity flag."""

	level = logging.DEBUG if verbose else logging.INFO
	logging.basicConfig(
		level=level,
		format="[%(asctime)s] %(levelname)s %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)


def normalize_group_key(value: object) -> str:
	"""Return a stable string representation for grouping keys (e.g. db_id)."""

	if value is None:
		return "<NULL>"
	if isinstance(value, float) and math.isnan(value):
		return "<NA>"
	return str(value)


def canonical_db_id(db_id: str) -> str:
	"""Return canonical identifier by removing chunk suffix from db_id."""

	if "_" not in db_id:
		return db_id
	prefix, _ = db_id.split("_", 1)
	return prefix if prefix else db_id


def list_hac_files(data_root: Path, hac: int) -> List[Path]:
	"""Return sorted parquet files for the requested HAC."""

	candidate_paths = [
		data_root / str(hac),
		data_root / f"HAC_{hac}",
	]
	hac_path = next((path for path in candidate_paths if path.exists()), None)
	if hac_path is None:
		LOGGER.warning(
			"HAC %s directory not found under %s (tried: %s)",
			hac,
			data_root,
			", ".join(str(path) for path in candidate_paths),
		)
		return []
	files = sorted(hac_path.glob(f"HAC{hac}_*.parquet"))
	if not files:
		files = sorted(hac_path.glob(f"HAC_{hac}_*.parquet"))
	if not files:
		files = sorted(hac_path.glob("*.parquet"))
	if not files:
		LOGGER.warning("No parquet files found for HAC %s under %s", hac, hac_path)
	return files


def parquet_row_count(path: Path) -> int:
	"""Return number of rows stored in a parquet file without loading it."""

	return pq.ParquetFile(path).metadata.num_rows


def compute_total_rows_per_hac(file_map: Mapping[int, List[Path]]) -> Dict[int, int]:
	"""Compute total rows per HAC using parquet metadata only."""

	totals: Dict[int, int] = {}
	for hac, files in file_map.items():
		total = 0
		for file_path in files:
			total += parquet_row_count(file_path)
		totals[hac] = total
		LOGGER.debug("HAC %s total rows: %s", hac, total)
	return totals


def largest_remainder_allocation(
	counts: Mapping[str, int],
	target: int,
	per_key_minimum: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
	"""Distribute *target* items proportionally using the largest remainder method.

	Args:
		counts: Mapping from key to available items.
		target: Desired total allocation.
		per_key_minimum: Optional minimum allocation per key (already capped
			to the available items).

	Returns:
		Allocation per key that sums (as closely as possible) to *target* while
		respecting availability and minimums.
	"""

	available_total = sum(counts.values())
	allocation: Dict[str, int] = {key: 0 for key in counts}
	if available_total == 0 or target <= 0:
		return allocation

	target = min(target, available_total)
	per_key_minimum = per_key_minimum or {}
	minimum_sum = 0
	for key, minimum in per_key_minimum.items():
		capped = min(minimum, counts.get(key, 0))
		per_key_minimum[key] = capped
		minimum_sum += capped
	if minimum_sum > target and minimum_sum > 0:
		LOGGER.warning(
			"Requested minimum allocations (%s) exceed target (%s); scaling minimums down.",
			minimum_sum,
			target,
		)
		factor = target / minimum_sum
		scaled_minimums: Dict[str, int] = {}
		fractions: List[tuple[float, str, int]] = []
		scaled_sum = 0
		for key, minimum in per_key_minimum.items():
			max_allowed = min(minimum, counts.get(key, 0))
			if max_allowed <= 0:
				scaled_minimums[key] = 0
				continue
			scaled_value = int(math.floor(max_allowed * factor))
			scaled_value = min(scaled_value, max_allowed)
			scaled_minimums[key] = scaled_value
			scaled_sum += scaled_value
			fractions.append((max_allowed * factor - scaled_value, key, max_allowed))
		remainder = target - scaled_sum
		if remainder > 0:
			sorted_candidates = sorted(fractions, reverse=True)
			while remainder > 0 and sorted_candidates:
				progressed = False
				for _, key, max_allowed in sorted_candidates:
					if remainder <= 0:
						break
					capacity = max_allowed - scaled_minimums[key]
					if capacity <= 0:
						continue
					scaled_minimums[key] += 1
					remainder -= 1
					progressed = True
					if remainder <= 0:
						break
				if not progressed:
					break
		per_key_minimum = scaled_minimums

	raw_allocation: Dict[str, float] = {}
	remainders: List[tuple[float, str]] = []
	for key, available in counts.items():
		proportion = (available / available_total) * target
		raw_allocation[key] = proportion
		base = min(int(math.floor(proportion)), available)
		allocation[key] = base
		remainders.append((proportion - base, key))

	for key, minimum in per_key_minimum.items():
		current = allocation.get(key, 0)
		required = min(minimum, counts.get(key, 0))
		if current < required:
			allocation[key] = required

	allocated_total = sum(allocation.values())
	diff = target - allocated_total
	if diff > 0:
		sorted_candidates = sorted(remainders, reverse=True)
		while diff > 0 and sorted_candidates:
			progressed = False
			for _, key in sorted_candidates:
				if diff <= 0:
					break
				capacity = counts[key] - allocation[key]
				if capacity <= 0:
					continue
				allocation[key] += 1
				diff -= 1
				progressed = True
				if diff <= 0:
					break
			if not progressed:
				break
	elif diff < 0:
		sorted_candidates = sorted(remainders)
		while diff < 0 and sorted_candidates:
			progressed = False
			for _, key in sorted_candidates:
				if diff >= 0:
					break
				minimum = per_key_minimum.get(key, 0)
				removable = allocation[key] - minimum
				if removable <= 0:
					continue
				allocation[key] -= 1
				diff += 1
				progressed = True
				if diff >= 0:
					break
			if not progressed:
				break

	if diff != 0:
		LOGGER.warning("Could not reach exact target; residual diff=%s", diff)

	return allocation


def weighted_allocation(
	capacities: Mapping[str, int],
	weights: Mapping[str, float],
	target: int,
	per_key_minimum: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
	"""Allocate *target* using weights while respecting per-key capacities."""

	allocation: Dict[str, int] = {key: 0 for key in capacities}
	available_total = sum(capacities.values())
	if available_total == 0 or target <= 0:
		return allocation

	target = min(target, available_total)
	per_key_minimum = per_key_minimum or {}
	processed_minimums: Dict[str, int] = {}
	minimum_sum = 0
	for key, minimum in per_key_minimum.items():
		capped = min(minimum, capacities.get(key, 0))
		processed_minimums[key] = capped
		minimum_sum += capped
	if minimum_sum > target and minimum_sum > 0:
		LOGGER.warning(
			"Requested minimum allocations (%s) exceed target (%s); scaling minimums down.",
			minimum_sum,
			target,
		)
		factor = target / minimum_sum
		scaled: Dict[str, int] = {}
		fractions: List[Tuple[float, str, int]] = []
		scaled_sum = 0
		for key, minimum in processed_minimums.items():
			capacity = capacities.get(key, 0)
			if capacity <= 0:
				scaled[key] = 0
				continue
			scaled_value = int(math.floor(minimum * factor))
			scaled_value = min(scaled_value, capacity)
			scaled[key] = scaled_value
			scaled_sum += scaled_value
			fractions.append((minimum * factor - scaled_value, key, capacity))
		remainder = target - scaled_sum
		if remainder > 0:
			sorted_candidates = sorted(fractions, reverse=True)
			while remainder > 0 and sorted_candidates:
				progressed = False
				for _, key, capacity in sorted_candidates:
					if remainder <= 0:
						break
					available = capacity - scaled[key]
					if available <= 0:
						continue
					scaled[key] += 1
					remainder -= 1
					progressed = True
					if remainder <= 0:
						break
				if not progressed:
					break
		processed_minimums = scaled

	effective_weights: Dict[str, float] = {}
	weight_total = 0.0
	for key, capacity in capacities.items():
		if capacity <= 0:
			continue
		weight = max(float(weights.get(key, 0.0)), 0.0)
		effective_weights[key] = weight
		weight_total += weight
	if weight_total <= 0.0:
		for key, capacity in capacities.items():
			if capacity > 0:
				effective_weights[key] = 1.0
		weight_total = float(len(effective_weights))

	remainders: List[Tuple[float, str]] = []
	for key, capacity in capacities.items():
		if capacity <= 0:
			allocation[key] = 0
			remainders.append((0.0, key))
			continue
		weight = effective_weights.get(key, 0.0)
		if weight_total > 0:
			proportion = (weight / weight_total) * target
		else:
			proportion = 0.0
		base = min(int(math.floor(proportion)), capacity)
		allocation[key] = base
		remainders.append((proportion - base, key))

	for key, minimum in processed_minimums.items():
		if allocation.get(key, 0) < minimum:
			allocation[key] = minimum

	diff = target - sum(allocation.values())
	if diff > 0:
		sorted_candidates = sorted(remainders, reverse=True)
		while diff > 0 and sorted_candidates:
			progressed = False
			for _, key in sorted_candidates:
				if diff <= 0:
					break
				capacity = capacities.get(key, 0)
				if allocation.get(key, 0) >= capacity:
					continue
				allocation[key] = allocation.get(key, 0) + 1
				diff -= 1
				progressed = True
				if diff <= 0:
					break
			if not progressed:
				break
	elif diff < 0:
		sorted_candidates = sorted(remainders)
		while diff < 0 and sorted_candidates:
			progressed = False
			for _, key in sorted_candidates:
				if diff >= 0:
					break
				minimum = processed_minimums.get(key, 0)
				alloc = allocation.get(key, 0)
				if alloc <= minimum:
					continue
				allocation[key] = alloc - 1
				diff += 1
				progressed = True
				if diff >= 0:
					break
			if not progressed:
				break

	if diff != 0:
		LOGGER.warning("Could not reach exact target with weighted allocation; residual diff=%s", diff)

	return allocation


def compute_db_counts(
	files: Iterable[Path],
	source_column: str,
	batch_size: int,
	max_read_retries: int = 3,
	retry_wait_seconds: float = 1.0,
	fail_on_read_error: bool = False,
) -> Dict[str, int]:
	"""Return counts of db_id per HAC by scanning the provided files."""

	counts: Dict[str, int] = defaultdict(int)
	readable_files = 0
	saw_any_file = False
	for file_path in files:
		saw_any_file = True
		retries = max(max_read_retries, 0)
		attempt = 0
		while True:
			batches_read = 0
			try:
				pf = pq.ParquetFile(file_path)
				if source_column not in pf.schema.names:
					raise KeyError(
						f"Column '{source_column}' not found in {file_path}; available columns: {pf.schema.names}"
					)
				for batch in pf.iter_batches(batch_size=batch_size, columns=[source_column]):
					batches_read += 1
					batch_index = batch.schema.get_field_index(source_column)
					if batch_index == -1:
						raise KeyError(
							f"Column '{source_column}' missing from batch while reading {file_path}"
						)
					array = batch.column(batch_index)
					# Drop nulls for value_counts, handle them separately.
					null_count = array.null_count
					non_null = array.drop_null()
					if len(non_null) > 0:
						counts_array = pc.value_counts(non_null)
						values = counts_array.field("values")
						freqs = counts_array.field("counts")
						for i in range(len(values)):
							key = normalize_group_key(values[i].as_py())
							counts[key] += int(freqs[i].as_py())
					if null_count:
						counts["<NULL>"] += int(null_count)
				readable_files += 1
				break
			except OSError as exc:
				if batches_read > 0:
					# Keep partial counts already collected and avoid re-reading duplicate batches.
					readable_files += 1
					LOGGER.warning(
						"I/O error while scanning %s after %s batches; keeping partial counts and skipping rest of file: %s",
						file_path,
						batches_read,
						exc,
					)
					break
				attempt += 1
				if attempt <= retries:
					wait_seconds = retry_wait_seconds * attempt
					LOGGER.warning(
						"I/O error while scanning %s (attempt %s/%s); retrying in %.1fs: %s",
						file_path,
						attempt,
						retries,
						wait_seconds,
						exc,
					)
					time.sleep(wait_seconds)
					continue
				if fail_on_read_error:
					raise
				LOGGER.warning(
					"Skipping unreadable parquet file after %s failed attempts: %s (%s)",
					retries,
					file_path,
					exc,
				)
				break

	if readable_files == 0 and saw_any_file:
		raise RuntimeError(
			"All parquet files failed during db count scanning. "
			"Increase --parquet-read-retries, reduce --batch-size, or fix storage I/O issues."
		)
	return counts


def ensure_directory(path: Path) -> None:
	"""Create directory if it does not already exist."""

	path.mkdir(parents=True, exist_ok=True)


def parse_pairwise_label(pair_label: str) -> Optional[Tuple[str, str]]:
	"""Parse a pairwise label such as '002_003' into canonical DB identifiers."""

	value = str(pair_label).strip()
	if not value or "_" not in value:
		return None
	left, right = value.split("_", 1)
	left = canonical_db_id(left.strip())
	right = canonical_db_id(right.strip())
	if not left or not right or left == right:
		return None
	return left, right


def load_pairwise_overlap_scores(csv_path: Path) -> Dict[str, float]:
	"""Load per-DB overlap totals from a HAC pairwise overlap CSV file."""

	df = pd.read_csv(csv_path)
	if df.empty:
		return {}

	pair_col: Optional[str] = None
	for candidate in ["pair", "db_pair", "pair_id", "Unnamed: 0"]:
		if candidate in df.columns:
			pair_col = candidate
			break
	if pair_col is None:
		pair_col = str(df.columns[0])

	overlap_col: Optional[str] = None
	for candidate in ["pairwise_overlaps", "overlap", "overlaps", "duplicates"]:
		if candidate in df.columns:
			overlap_col = candidate
			break
	if overlap_col is None:
		raise KeyError(
			f"Could not infer overlap column in {csv_path}; available columns: {list(df.columns)}"
		)

	scores: Dict[str, float] = defaultdict(float)
	for _, row in df.iterrows():
		pair = parse_pairwise_label(row[pair_col])
		if pair is None:
			continue
		left, right = pair
		overlap = float(row[overlap_col])
		if not math.isfinite(overlap) or overlap <= 0.0:
			continue
		scores[left] += overlap
		scores[right] += overlap
	return dict(scores)


def compute_similarity_penalties(
	aggregate_counts: Mapping[str, int],
	overlap_scores: Mapping[str, float],
	strength: float,
) -> Dict[str, float]:
	"""Return per-DB penalty factors in [0, 1] based on overlap-to-size ratio."""

	penalties: Dict[str, float] = {}
	if strength <= 0.0:
		return penalties

	for base, total_count in aggregate_counts.items():
		if total_count <= 0:
			penalties[base] = 0.0
			continue
		overlap_sum = max(float(overlap_scores.get(base, 0.0)), 0.0)
		redundancy_ratio = overlap_sum / float(total_count)
		penalty = 1.0 / (1.0 + strength * redundancy_ratio)
		penalties[base] = max(min(penalty, 1.0), 1e-6)
	return penalties


def build_plan(args: argparse.Namespace) -> None:
	data_root = Path(args.data_root).expanduser()
	pairwise_similarity_root = (
		Path(args.pairwise_similarity_dir).expanduser()
		if args.pairwise_similarity_dir
		else None
	)
	hac_ids = list(range(args.hac_min, args.hac_max + 1))

	file_map: Dict[int, List[Path]] = {hac: list_hac_files(data_root, hac) for hac in hac_ids}
	total_rows_per_hac = compute_total_rows_per_hac(file_map)
	total_rows = sum(total_rows_per_hac.values())
	if total_rows == 0:
		raise RuntimeError("No rows detected in the selected HAC range; aborting.")

	hac_minimums = {
		str(hac): min(args.min_hac_samples, total_rows_per_hac[hac])
		for hac in hac_ids
	}
	hac_capacities = {str(hac): total_rows_per_hac[hac] for hac in hac_ids}
	hac_weights: Dict[str, float] = {}
	for hac_str, capacity in hac_capacities.items():
		if capacity <= 0:
			hac_weights[hac_str] = 0.0
		elif args.hac_weight_power == 0:
			hac_weights[hac_str] = 1.0
		else:
			hac_weights[hac_str] = float(capacity) ** args.hac_weight_power
	hac_allocation = weighted_allocation(
		hac_capacities,
		hac_weights,
		args.total_samples,
		per_key_minimum=hac_minimums if args.min_hac_samples > 0 else None,
	)

	per_hac_details = {}
	sampling_fraction = args.total_samples / total_rows
	for hac in hac_ids:
		files = file_map[hac]
		hac_key = str(hac)
		if not files:
			per_hac_details[hac_key] = {
				"total_rows": total_rows_per_hac[hac],
				"target_samples": 0,
				"db_breakdown": {},
			}
			continue
		db_counts = compute_db_counts(
			files,
			args.source_column,
			args.batch_size,
			max_read_retries=args.parquet_read_retries,
			retry_wait_seconds=args.parquet_retry_wait_seconds,
			fail_on_read_error=args.fail_on_parquet_read_error,
		)
		if not db_counts:
			LOGGER.warning("No %s values found for HAC %s", args.source_column, hac)
			per_hac_details[hac_key] = {
				"total_rows": total_rows_per_hac[hac],
				"target_samples": 0,
				"db_breakdown": {},
			}
			continue
		base_counts: Dict[str, int] = {}
		for raw_id, count in db_counts.items():
			base_id = canonical_db_id(raw_id)
			base_counts[base_id] = base_counts.get(base_id, 0) + count

		aggregate_counts = {base: int(rows) for base, rows in base_counts.items()}
		hac_target = hac_allocation.get(hac_key, 0)
		similarity_penalties: Dict[str, float] = {}
		if pairwise_similarity_root and args.similarity_weight_strength > 0.0:
			pairwise_csv = pairwise_similarity_root / str(hac) / "pairwise_duplication.csv"
			if pairwise_csv.exists():
				try:
					overlap_scores = load_pairwise_overlap_scores(pairwise_csv)
					similarity_penalties = compute_similarity_penalties(
						aggregate_counts,
						overlap_scores,
						args.similarity_weight_strength,
					)
				except Exception as exc:
					LOGGER.warning(
						"Could not apply similarity weighting for HAC %s from %s: %s",
						hac,
						pairwise_csv,
						exc,
					)
			else:
				LOGGER.debug(
					"No pairwise duplication CSV for HAC %s at %s; using size-only DB weights.",
					hac,
					pairwise_csv,
				)
		per_base_minimum = {}
		if (
			args.min_db_samples > 0
			or args.min_db_fraction > 0
			or args.min_db_hac_fraction > 0.0
		):
			for base, total_count in aggregate_counts.items():
				min_samples = 0
				if args.min_db_samples > 0:
					min_samples = max(min_samples, args.min_db_samples)
				if args.min_db_fraction > 0:
					min_samples = max(
						min_samples,
						math.ceil(total_count * args.min_db_fraction),
					)
				if args.min_db_hac_fraction > 0.0:
					min_samples = max(
						min_samples,
						math.ceil(hac_target * args.min_db_hac_fraction),
					)
				per_base_minimum[base] = min(min_samples, total_count)

		base_weights = {}
		for base, total_count in aggregate_counts.items():
			if total_count <= 0:
				base_weights[base] = 0.0
			else:
				size_weight = math.pow(float(total_count), args.db_weight_power)
				penalty = similarity_penalties.get(base, 1.0)
				base_weights[base] = size_weight * penalty
		base_allocation = weighted_allocation(
			aggregate_counts,
			base_weights,
			hac_target,
			per_base_minimum if per_base_minimum else None,
		)

		breakdown: Dict[str, object] = {}
		for base, rows in base_counts.items():
			base_target = int(base_allocation.get(base, 0))
			breakdown[base] = {
				"rows": int(rows),
				"weight": float(base_weights.get(base, 0.0)),
				"similarity_penalty": float(similarity_penalties.get(base, 1.0)),
				"target_samples": base_target,
			}

		per_hac_details[hac_key] = {
			"total_rows": total_rows_per_hac[hac],
			"target_samples": hac_target,
			"db_breakdown": breakdown,
		}

	plan = {
		"plan_version": 2,
		"data_root": str(data_root),
		"source_column": args.source_column,
		"total_samples": args.total_samples,
		"sampling_fraction": sampling_fraction,
		"hac_min": args.hac_min,
		"hac_max": args.hac_max,
		"batch_size": args.batch_size,
		"parquet_read_retries": args.parquet_read_retries,
		"parquet_retry_wait_seconds": args.parquet_retry_wait_seconds,
		"fail_on_parquet_read_error": args.fail_on_parquet_read_error,
		"min_hac_samples": args.min_hac_samples,
		"min_db_samples": args.min_db_samples,
		"min_db_fraction": args.min_db_fraction,
		"min_db_hac_fraction": args.min_db_hac_fraction,
		"hac_weight_power": args.hac_weight_power,
		"db_weight_power": args.db_weight_power,
		"pairwise_similarity_dir": str(pairwise_similarity_root) if pairwise_similarity_root else None,
		"similarity_weight_strength": args.similarity_weight_strength,
		"total_rows": total_rows,
		"hac_overview": {
			str(hac): {
				"total_rows": total_rows_per_hac[hac],
				"target_samples": hac_allocation.get(str(hac), 0),
			}
			for hac in hac_ids
		},
		"hac_details": per_hac_details,
	}

	output_path = Path(args.output).expanduser()
	ensure_directory(output_path.parent)
	with output_path.open("w", encoding="utf-8") as fh:
		json.dump(plan, fh, indent=2)
	LOGGER.info(
		"Sampling plan written to %s (overall fraction %.6f)",
		output_path,
		sampling_fraction,
	)


def load_plan(path: Path) -> Mapping[str, object]:
	with path.open("r", encoding="utf-8") as fh:
		return json.load(fh)


def parse_hac_selection(selection: List[str], available: Iterable[str]) -> List[str]:
	if len(selection) == 1 and selection[0].lower() == "all":
		return sorted(available, key=lambda value: int(value))
	return [str(int(item)) for item in selection]


def sample_hac_multi(
	hac: str,
	files: List[Path],
	source_column: str,
	quotas: Mapping[str, int],
	batch_size: int,
	seeds: List[int],
	columns: Optional[List[str]] = None,
) -> Dict[int, pd.DataFrame]:
	"""Return sampled rows for a single HAC for each provided seed.

	The HAC's parquet shards are streamed once; for every batch each seed draws
	its own independent rows using a dedicated ``numpy.random.Generator``
	initialised from ``SeedSequence.spawn`` so the per-seed streams are
	statistically independent. Each seed keeps its own quota-collection state.
	"""

	if not seeds:
		return {}
	total_target = sum(quotas.values())
	results: Dict[int, pd.DataFrame] = {s: pd.DataFrame() for s in seeds}
	if total_target == 0:
		LOGGER.info("HAC %s has zero target samples; skipping.", hac)
		return results

	# Independent streams per seed (spawn from a root SeedSequence keyed on hac).
	root_ss = np.random.SeedSequence([int(hac), *[int(s) for s in seeds]])
	child_ss = root_ss.spawn(len(seeds))
	rngs: Dict[int, np.random.Generator] = {
		s: np.random.default_rng(ss) for s, ss in zip(seeds, child_ss)
	}
	collected: Dict[int, Dict[str, int]] = {
		s: {key: 0 for key in quotas} for s in seeds
	}
	total_collected: Dict[int, int] = {s: 0 for s in seeds}
	sampled_frames: Dict[int, List[pd.DataFrame]] = {s: [] for s in seeds}

	def all_done() -> bool:
		return all(total_collected[s] >= total_target for s in seeds)

	for file_path in files:
		if all_done():
			break
		pf = pq.ParquetFile(file_path)
		for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
			if all_done():
				break
			df = batch.to_pandas()
			if source_column not in df.columns:
				raise KeyError(
					f"Column '{source_column}' not available in chunk from {file_path}"
				)
			canonical_keys = df[source_column].map(
				lambda value: canonical_db_id(normalize_group_key(value))
			)
			# Group once per batch and reuse across all seeds.
			groups = {
				key: group.index.to_numpy()
				for key, group in df.groupby(canonical_keys, dropna=False)
			}
			for s in seeds:
				if total_collected[s] >= total_target:
					continue
				rng = rngs[s]
				seed_collected = collected[s]
				selected_indices: List[np.ndarray] = []
				seed_taken = 0
				for key, group_indices in groups.items():
					target_for_key = quotas.get(key, 0)
					if target_for_key == 0:
						continue
					remaining = target_for_key - seed_collected.get(key, 0)
					if remaining <= 0:
						continue
					take = min(remaining, len(group_indices))
					if take <= 0:
						continue
					if take == len(group_indices):
						choice = group_indices
					else:
						choice = rng.choice(group_indices, size=take, replace=False)
					selected_indices.append(choice)
					seed_collected[key] = seed_collected.get(key, 0) + take
					seed_taken += take
				if selected_indices:
					combined_idx = np.concatenate(selected_indices)
					sampled_frames[s].append(df.loc[combined_idx])
				total_collected[s] += seed_taken

	for s in seeds:
		if total_collected[s] < total_target:
			LOGGER.warning(
				"HAC %s seed %s: collected %s rows but target was %s",
				hac,
				s,
				total_collected[s],
				total_target,
			)
		if not sampled_frames[s]:
			results[s] = pd.DataFrame()
			continue
		sampled_df = pd.concat(sampled_frames[s], ignore_index=True)
		if source_column in sampled_df.columns:
			sampled_df["db_id"] = sampled_df[source_column].map(
				lambda value: canonical_db_id(normalize_group_key(value))
			)
		results[s] = sampled_df
	return results


def sample_hac(
	hac: str,
	files: List[Path],
	source_column: str,
	quotas: Mapping[str, int],
	batch_size: int,
	seed: int,
	columns: Optional[List[str]] = None,
) -> pd.DataFrame:
	"""Return sampled rows for a single HAC according to the provided quotas."""

	rng = np.random.default_rng(seed)
	collected: Dict[str, int] = {key: 0 for key in quotas}
	total_target = sum(quotas.values())
	if total_target == 0:
		LOGGER.info("HAC %s has zero target samples; skipping.", hac)
		return pd.DataFrame()

	sampled_frames: List[pd.DataFrame] = []
	total_collected = 0
	for file_path in files:
		if total_collected >= total_target:
			break
		pf = pq.ParquetFile(file_path)
		for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
			df = batch.to_pandas()
			if source_column not in df.columns:
				raise KeyError(
					f"Column '{source_column}' not available in chunk from {file_path}"
				)
			selected_indices: List[np.ndarray] = []
			canonical_keys = df[source_column].map(
				lambda value: canonical_db_id(normalize_group_key(value))
			)
			for key, group in df.groupby(canonical_keys, dropna=False):
				target_for_key = quotas.get(key, 0)
				if target_for_key == 0:
					continue
				remaining = target_for_key - collected.get(key, 0)
				if remaining <= 0:
					continue
				group_indices = group.index.to_numpy()
				take = min(remaining, len(group_indices))
				if take <= 0:
					continue
				if take == len(group_indices):
					choice = group_indices
				else:
					choice = rng.choice(group_indices, size=take, replace=False)
				selected_indices.append(choice)
				collected[key] = collected.get(key, 0) + take
				total_collected += take
			if selected_indices:
				combined_idx = np.concatenate(selected_indices)
				sampled_frames.append(df.loc[combined_idx])
			if total_collected >= total_target:
				break

	if total_collected < total_target:
		LOGGER.warning(
			"HAC %s: collected %s rows but target was %s", hac, total_collected, total_target
		)

	if not sampled_frames:
		return pd.DataFrame()
	sampled_df = pd.concat(sampled_frames, ignore_index=True)
	if source_column in sampled_df.columns:
		sampled_df["db_id"] = sampled_df[source_column].map(
			lambda value: canonical_db_id(normalize_group_key(value))
		)
	return sampled_df


def execute_sampling(args: argparse.Namespace) -> None:
	plan_path = Path(args.plan).expanduser()
	plan = load_plan(plan_path)

	available_hacs = plan.get("hac_details", {})
	hac_list = parse_hac_selection(args.hac, available_hacs.keys())

	data_root = Path(args.data_root).expanduser() if args.data_root else Path(plan["data_root"])
	output_dir = Path(args.output_dir).expanduser()
	ensure_directory(output_dir)

	columns = args.columns if args.columns else None
	batch_size = args.batch_size or plan.get("batch_size", 100_000)

	for hac in hac_list:
		if hac not in available_hacs:
			LOGGER.warning("HAC %s not present in plan; skipping", hac)
			continue
		files = list_hac_files(data_root, int(hac))
		if not files:
			LOGGER.warning("HAC %s has no files in %s; skipping", hac, data_root)
			continue
		hac_plan = available_hacs[hac]
		quotas: Dict[str, int] = {}

		def add_quota(db_key: str, target: int) -> None:
			if target <= 0:
				return
			canonical_key = canonical_db_id(db_key)
			quotas[canonical_key] = quotas.get(canonical_key, 0) + target
		db_breakdown = hac_plan.get("db_breakdown", {})
		for base_id, entry in db_breakdown.items():
			raw_chunks = entry.get("raw_chunks") if isinstance(entry, dict) else None
			if raw_chunks:
				for raw_id, chunk_entry in raw_chunks.items():
					target = int(chunk_entry.get("target_samples", 0))
					add_quota(raw_id, target)
			else:
				target = int(entry.get("target_samples", 0))
				add_quota(base_id, target)
		if not quotas:
			LOGGER.info("HAC %s has no positive quotas; skipping", hac)
			continue
		if getattr(args, "seeds", None):
			# Multi-seed mode: one pass over HAC shards, N independent samples.
			seeds = [int(s) for s in args.seeds]
			LOGGER.info(
				"Sampling HAC %s with %s seeds (%s files, %s target rows)",
				hac,
				len(seeds),
				len(files),
				sum(quotas.values()),
			)
			per_seed = sample_hac_multi(
				hac=hac,
				files=files,
				source_column=plan["source_column"],
				quotas=quotas,
				batch_size=batch_size,
				seeds=seeds,
				columns=columns,
			)
			for s, sampled_df in per_seed.items():
				if sampled_df.empty:
					LOGGER.warning("HAC %s seed %s produced an empty sample", hac, s)
					continue
				seed_dir = output_dir / f"seed{s}"
				ensure_directory(seed_dir)
				output_path = seed_dir / f"sampled_HAC{int(hac):02d}.parquet"
				sampled_df.to_parquet(output_path, index=False)
				summary = {
					"hac": hac,
					"seed": s,
					"rows": int(len(sampled_df)),
					"columns": list(sampled_df.columns),
				}
				summary_path = seed_dir / f"sampled_HAC{int(hac):02d}_summary.json"
				with summary_path.open("w", encoding="utf-8") as fh:
					json.dump(summary, fh, indent=2)
				LOGGER.info("HAC %s seed %s written to %s", hac, s, output_path)
			continue
		seed = args.seed + int(hac)
		LOGGER.info(
			"Sampling HAC %s with seed %s (%s files, %s target rows)",
			hac,
			seed,
			len(files),
			sum(quotas.values()),
		)
		sampled_df = sample_hac(
			hac=hac,
			files=files,
			source_column=plan["source_column"],
			quotas=quotas,
			batch_size=batch_size,
			seed=seed,
			columns=columns,
		)
		if sampled_df.empty:
			LOGGER.warning("HAC %s produced an empty sample", hac)
			continue
		output_path = output_dir / f"sampled_HAC{int(hac):02d}.parquet"
		sampled_df.to_parquet(output_path, index=False)
		summary = {
			"hac": hac,
			"rows": int(len(sampled_df)),
			"columns": list(sampled_df.columns),
		}
		summary_path = output_dir / f"sampled_HAC{int(hac):02d}_summary.json"
		with summary_path.open("w", encoding="utf-8") as fh:
			json.dump(summary, fh, indent=2)
		LOGGER.info("HAC %s sample written to %s", hac, output_path)


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Create and execute HAC sampling plans")
	parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
	subparsers = parser.add_subparsers(dest="command", required=True)

	plan_parser = subparsers.add_parser("plan", help="Build sampling plan")
	plan_parser.add_argument("--data-root", required=True, help="Root directory containing HAC folders")
	plan_parser.add_argument("--hac-min", type=int, default=8, help="Lowest HAC to include (default: 8)")
	plan_parser.add_argument("--hac-max", type=int, default=55, help="Highest HAC to include (default: 55)")
	plan_parser.add_argument("--total-samples", type=int, required=True, help="Total number of rows to sample")
	plan_parser.add_argument(
		"--source-column",
		default="db_id",
		help="Column identifying the originating database (default: db_id)",
	)
	plan_parser.add_argument(
		"--min-hac-samples",
		type=int,
		default=0,
		help="Minimum rows to allocate to each HAC (default: 0)",
	)
	plan_parser.add_argument(
		"--min-db-samples",
		type=int,
		default=0,
		help="Minimum rows to allocate to each db_id within a HAC (default: 0)",
	)
	plan_parser.add_argument(
		"--min-db-fraction",
		type=float,
		default=0.0,
		help="Minimum fraction per db_id (e.g. 0.001 ensures at least 0.1%%).",
	)
	plan_parser.add_argument(
		"--min-db-hac-fraction",
		type=float,
		default=0.0,
		help="Minimum fraction of the HAC target to allocate per db_id (within each HAC).",
	)
	plan_parser.add_argument(
		"--hac-weight-power",
		type=float,
		default=1.0,
		help="Power applied to HAC sizes when allocating total samples (0 gives uniform share).",
	)
	plan_parser.add_argument(
		"--db-weight-power",
		type=float,
		default=1.0,
		help="Power applied to db sizes when distributing per-db quotas (0 gives uniform share).",
	)
	plan_parser.add_argument(
		"--pairwise-similarity-dir",
		default="",
		help=(
			"Optional root directory containing HAC/<hac>/pairwise_duplication.csv "
			"files used to penalize highly overlapping DBs."
		),
	)
	plan_parser.add_argument(
		"--similarity-weight-strength",
		type=float,
		default=0.0,
		help=(
			"Strength of similarity penalty from pairwise overlaps (0 disables; "
			"higher values reduce weights for redundant DBs)."
		),
	)
	plan_parser.add_argument(
		"--batch-size",
		type=int,
		default=200_000,
		help="Batch size used while scanning parquet files (default: 200000)",
	)
	plan_parser.add_argument(
		"--parquet-read-retries",
		type=int,
		default=3,
		help="Number of retries for parquet read I/O errors before skipping a file (default: 3)",
	)
	plan_parser.add_argument(
		"--parquet-retry-wait-seconds",
		type=float,
		default=1.0,
		help="Base wait time (seconds) before parquet read retries; waits scale by attempt (default: 1.0)",
	)
	plan_parser.add_argument(
		"--fail-on-parquet-read-error",
		action="store_true",
		help="Fail immediately if a parquet file cannot be read after retries (default: disabled, unreadable files are skipped)",
	)
	plan_parser.add_argument("--output", required=True, help="Path to write the sampling plan JSON")

	sample_parser = subparsers.add_parser("sample", help="Materialise samples from an existing plan")
	sample_parser.add_argument("--plan", required=True, help="Path to the sampling plan JSON")
	sample_parser.add_argument(
		"--hac",
		nargs="+",
		required=True,
		help="HAC identifiers to sample (use 'all' for the full range)",
	)
	sample_parser.add_argument("--output-dir", required=True, help="Directory where sampled files are stored")
	sample_parser.add_argument(
		"--data-root",
		help="Optional override for data root (defaults to value stored in plan)",
	)
	sample_parser.add_argument(
		"--batch-size",
		type=int,
		default=0,
		help="Batch size when reading parquet files (default: plan batch size)",
	)
	sample_parser.add_argument(
		"--seed",
		type=int,
		default=13,
		help="Base RNG seed; HAC id is added to derive per-HAC seeds",
	)
	sample_parser.add_argument(
		"--seeds",
		type=int,
		nargs="+",
		help=(
			"If provided, run multi-seed mode: read each HAC's shards once and "
			"produce one sample per seed under <output-dir>/seed<SEED>/. "
			"Streams are made independent via SeedSequence.spawn. Overrides --seed."
		),
	)
	sample_parser.add_argument(
		"--columns",
		nargs="+",
		help="Optional subset of columns to retain in the sample",
	)

	return parser


def main(argv: Optional[List[str]] = None) -> None:
	parser = build_parser()
	args = parser.parse_args(argv)
	configure_logging(args.verbose)

	if args.command == "plan":
		build_plan(args)
	elif args.command == "sample":
		execute_sampling(args)
	else:
		parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":
	main()
