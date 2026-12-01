# MolDBSampling

Stratified sampling from a molecular library too large to shuffle.

The problem it was written for: a combined library of about 1.3e11 molecules,
stored as parquet shards partitioned by heavy atom count, assembled from a dozen
source catalogues that overlap each other. You want a few million molecules out
of it that still look like the whole thing, and you cannot load it, sort it, or
draw a global random sample.

## How it works

Two steps, because the first is cheap and the second is not.

**Plan.** Scan the shards once and count rows per heavy atom count and per source
database. Write a JSON plan that says exactly how many rows to take from each
bucket. Nothing is read twice and no molecules move.

**Sample.** Read the plan and draw that many rows per bucket, streaming in
batches so a single heavy atom count never has to fit in memory. One output file
per stratum, so it parallelises as a job array.

`--seeds` draws several independent samples in one pass: the shards are read once
and each seed keeps its own quota state, with streams separated by
`SeedSequence.spawn`. For replicate samples that matters, because the read is the
expensive part and doing it once instead of n times is most of the cost.

## The allocation

The point of the plan step is that proportional sampling is usually the wrong
answer. A library like this is dominated by a few huge catalogues in the middle of
the size range, so a proportional draw returns almost nothing from the small and
large ends and almost nothing from the smaller catalogues.

Three knobs, each with the neutral value as the default:

**Stratum weight.** A heavy atom count's share of the budget is
`rows ** hac_weight_power`. At 1 that is proportional sampling, at 0 every
stratum gets an equal share, and 0.5 sits between — large strata still get more,
but sub-linearly, so the tails survive.

**Source weight.** Within a stratum, a source database's share is
`rows ** db_weight_power`, same reasoning. Production runs used 0.5.

**Overlap penalty.** Catalogues of purchasable compounds duplicate each other
heavily, and a source that is mostly a copy of another should not get a full
share. Given pairwise overlap counts per stratum, each source gets

```
penalty = 1 / (1 + strength · redundancy)      redundancy = overlaps / rows
```

and its weight is multiplied by it. At `strength = 0` the penalty is off. This is
optional and needs `pairwise_duplication.csv` per stratum; without it the
sampling is size-weighted only.

On top of that, four floors stop any bucket being rounded out of existence
entirely: a minimum per stratum and per source, as an absolute count or as a
fraction of the stratum's budget.

## Usage

```bash
pip install -r requirements.txt
```

```bash
# 1. count once, decide the allocation
python stratified_sample.py plan \
    --data-root /path/to/library/cleaned \
    --hac-min 8 --hac-max 55 \
    --total-samples 15000000 \
    --hac-weight-power 0.5 --db-weight-power 0.5 \
    --min-db-hac-fraction 0.01 \
    --output sampling_plan.json

# 2. materialise it, one stratum per task
python stratified_sample.py sample \
    --plan sampling_plan.json \
    --hac 8 \
    --output-dir sampled/
```

`--data-root` points at a directory of per-stratum folders, each holding parquet
shards with a column naming the source database (`db_id` by default, see
`--source-column`).

To add the overlap penalty, pass `--pairwise-similarity-dir` and
`--similarity-weight-strength`.

Then look at what you got:

```bash
python plot_plan.py sampling_plan.json --output plan_density.png
python plot_distributions.py --input sampled/hac_08.parquet --output dist.png
```

`plot_plan.py` draws the planned allocation as a stacked bar per stratum,
coloured by source, which is the quickest way to see whether the weighting did
what you wanted before spending the hours to materialise it.
`plot_distributions.py` checks the sample afterwards: it recomputes heavy atom
count from the SMILES rather than trusting the partition the rows came from, so a
mismatch shows up as a stratum landing in the wrong bar.

## Notes

Reading tens of thousands of parquet files off a shared filesystem fails
occasionally, so reads retry with a wait and then skip the file, counting what it
skipped. `--fail-on-parquet-read-error` turns that into a hard failure instead,
which is what you want for a final run.

The plan is written before anything is drawn, so the allocation can be reviewed,
diffed and argued about separately from the sample it produces.

No library data is included here. The plans and samples from the run this was
written for are not public, and the source catalogues have their own licences.

## Acknowledgement

Written at the Barcelona Supercomputing Center, Electronic and Atomic Protein
Modelling group.

MIT licensed, see [LICENSE](LICENSE).
