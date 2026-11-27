#!/usr/bin/env python3
"""Submit Chrom2Vec and/or Chromnitron inference as slurm jobs.

  --mode chrom2vec     FASTQ -> normalized ATAC zarr/bigwig   (samplesheet_chrom2vec.csv)
  --mode chromnitron   ATAC zarr -> predicted CAP binding     (samplesheet_chromnitron.csv)
  --mode both          both, each sample's inference waits (afterok) on that sample's chrom2vec job

Samplesheets
  chrom2vec    : sample,fastq_1,fastq_2,replicate   (rows sharing a sample are replicates, merged)
  chromnitron  : sample,atac_path,caps,locus_bed
                   atac_path  blank -> <output_dir>/chrom2vec/<sample>/s8_normalized/genrich_normalized.zarr
                   caps       ';'-separated; one Slurm job is submitted per sample/CAP pair,
                              blank -> CTCF
                   locus_bed  blank -> inference_config.input.default_locus_bed

Per-task configs are rendered into <output_dir>/_batch/<run_name>/ and the existing
chrom2vec/src/main.py and chromnitron/inference.py are run on them unchanged.
Use --dry-run to render everything and print the sbatch commands without submitting.
"""
import argparse
import copy
import csv
import os
import re
import shlex
import subprocess
import sys

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C2V_SBATCH = os.path.join(REPO_ROOT, "chrom2vec", "src", "slurm", "submit_chrom2vec.sh")
SETUP_SBATCH = os.path.join(REPO_ROOT, "chrom2vec", "src", "slurm", "setup_resources.sh")
INFER_SBATCH = os.path.join(REPO_ROOT, "chromnitron", "slurm", "submit_infer.sh")
MODULE_PATH = os.path.join(REPO_ROOT, "chrom2vec", "src", "Chrom2VecModules")

SAMPLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
C2V_FINAL = "s9_bigwig/genrich_normalized.bw"
C2V_ZARR = "s8_normalized/genrich_normalized.zarr"
DEFAULT_CAPS = ["CTCF"]


class SheetError(Exception):
    pass


def resolve(path):
    """Relative paths in the config and samplesheets are relative to the repo root."""
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def read_sheet(path, required):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in required if c not in header]
        if missing:
            raise SheetError("%s: missing column(s) %s (found %s)" % (path, missing, header))
        rows = []
        for i, row in enumerate(reader, start=2):
            row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            if not any(row.values()):
                continue
            row["_line"] = i
            rows.append(row)
    if not rows:
        raise SheetError("%s: no samples" % path)
    return rows


def check_sample(name, where):
    if not SAMPLE_RE.match(name):
        raise SheetError("%s: invalid sample name %r (use letters, digits, '.', '_', '-')" % (where, name))


def parse_chrom2vec_sheet(path):
    """-> {sample: {'rep1': {'R1': path, 'R2': path}, ...}} preserving sheet order."""
    samples = {}
    for row in read_sheet(path, ["sample", "fastq_1", "fastq_2"]):
        where = "%s line %d" % (path, row["_line"])
        sample = row["sample"]
        check_sample(sample, where)
        if not row["fastq_1"] or not row["fastq_2"]:
            raise SheetError("%s: fastq_1 and fastq_2 are both required (main.py is paired-end only)" % where)
        r1, r2 = resolve(row["fastq_1"]), resolve(row["fastq_2"])
        for p in (r1, r2):
            if not os.path.isfile(p):
                raise SheetError("%s: FASTQ not found: %s" % (where, p))
        reps = samples.setdefault(sample, {})
        rep_id = row.get("replicate", "")
        rep = "rep%s" % rep_id if rep_id else "rep%d" % (len(reps) + 1)
        if rep in reps:
            raise SheetError("%s: duplicate replicate %s for sample %s" % (where, rep, sample))
        reps[rep] = {"R1": r1, "R2": r2}
    return samples


def parse_chromnitron_sheet(path, default_locus):
    """-> list of {'sample', 'atac_path' or None, 'caps', 'locus_bed'}.

    Samples may occur on multiple rows to submit different CAPs independently.
    A sample/CAP pair may occur only once, since both jobs would write the same output.
    """
    out, seen_pairs = [], set()
    for row in read_sheet(path, ["sample"]):
        where = "%s line %d" % (path, row["_line"])
        sample = row["sample"]
        check_sample(sample, where)
        caps = [c.strip() for c in row.get("caps", "").split(";") if c.strip()] or list(DEFAULT_CAPS)
        for cap in caps:
            pair = (sample, cap)
            if pair in seen_pairs:
                raise SheetError("%s: duplicate CAP %s for sample %s" % (where, cap, sample))
            seen_pairs.add(pair)
        locus = resolve(row["locus_bed"]) if row.get("locus_bed") else default_locus
        if not os.path.isfile(locus):
            raise SheetError("%s: locus bed not found: %s" % (where, locus))
        atac = row.get("atac_path", "")
        if atac and not atac.rstrip("/").endswith(".zarr"):
            raise SheetError("%s: atac_path must be a .zarr, got %s" % (where, atac))
        out.append({"sample": sample, "atac_path": resolve(atac).rstrip("/") if atac else None,
                    "caps": caps, "locus_bed": locus})
    return out


def sbatch_opts(sec):
    """slurm.<section> entries -> sbatch CLI options (anything unset keeps the script's default)."""
    flag = {"partition": "-p", "cpus": "-c", "mem": "--mem", "time": "--time",
            "gres": "--gres", "exclude": "--exclude", "account": "-A", "qos": "--qos"}
    opts = []
    for key, value in (sec or {}).items():
        if value in (None, ""):
            continue
        if key == "time" and not isinstance(value, str):
            raise SheetError("slurm time must be quoted in the config, e.g. time: \"24:00:00\" (got %r)" % (value,))
        if key not in flag:
            raise SheetError("config slurm option %r not supported (allowed: %s)" % (key, sorted(flag)))
        opts += [flag[key], str(value)]
    return opts


class Submitter:
    def __init__(self, dry_run, logs_dir, env_file):
        self.dry_run, self.logs_dir, self.env_file = dry_run, logs_dir, env_file
        self.n = 0

    def submit(self, name, script, args, opts, deps=()):
        cmd = ["sbatch", "--parsable", "-J", name,
               "-o", os.path.join(self.logs_dir, "%x_%j.out"),
               "-e", os.path.join(self.logs_dir, "%x_%j.err"),
               "--export", "ALL,REPO_ROOT=%s,ENV_SETUP_FILE=%s" % (REPO_ROOT, self.env_file)]
        if deps:
            cmd += ["--dependency", "afterok:" + ":".join(deps)]
        cmd += opts + [script] + list(args)
        if self.dry_run:
            self.n += 1
            print("  [dry-run] " + " ".join(shlex.quote(c) for c in cmd))
            return "DRYRUN%d" % self.n
        job = subprocess.check_output(cmd, universal_newlines=True).strip().split(";")[0]
        print("  submitted %s -> job %s" % (name, job))
        return job


def write_yaml(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["chrom2vec", "chromnitron", "both"], required=True)
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "config", "config.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="render configs and print sbatch commands only")
    ap.add_argument("--force", action="store_true", help="resubmit chrom2vec even if its final bigwig exists")
    ap.add_argument("--dependency", default="",
                    help="existing slurm job id(s), comma-separated; every inference job waits (afterok) on them. "
                         "Skips the check that the ATAC zarr already exists.")
    args = ap.parse_args()
    args.dependency = [j.strip() for j in args.dependency.split(",") if j.strip()]
    for j in args.dependency:
        if not j.isdigit():
            ap.error("--dependency expects numeric job ids, got %r" % j)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    try:
        run(args, cfg)
    except SheetError as e:
        sys.exit("ERROR: " + str(e))


def run(args, cfg):
    do_c2v = args.mode in ("chrom2vec", "both")
    do_inf = args.mode in ("chromnitron", "both")

    if not cfg.get("output_dir"):
        raise SheetError("output_dir is not set in %s" % args.config)
    out = resolve(cfg["output_dir"])
    pc = cfg["pipeline_config"]
    run_name = pc["run_name"]
    batch_dir = os.path.join(out, "_batch", run_name)
    logs_dir = os.path.join(batch_dir, "logs")
    c2v_out = os.path.join(out, "chrom2vec")
    infer_out = os.path.join(out, "chromnitron")
    slurm = cfg.get("slurm") or {}

    # ---- parse + validate everything before submitting anything
    c2v_samples = {}
    if do_c2v:
        c2v_samples = parse_chrom2vec_sheet(resolve(pc["samplesheet"]))

    inf_rows = []
    if do_inf:
        default_locus = resolve(cfg["inference_config"]["input"]["default_locus_bed"])
        inf_rows = parse_chromnitron_sheet(resolve(pc["chromnitron_samplesheet"]), default_locus)
        for r in inf_rows:
            r["from_c2v"] = r["atac_path"] is None
            if r["from_c2v"]:
                r["atac_path"] = os.path.join(c2v_out, r["sample"], C2V_ZARR)
                if args.mode == "both" and r["sample"] not in c2v_samples:
                    raise SheetError("sample %s has no atac_path and is not in the chrom2vec samplesheet" % r["sample"])
                if args.mode == "chromnitron" and not args.dependency and not os.path.isdir(r["atac_path"]):
                    raise SheetError("sample %s has no atac_path and no prior chrom2vec output at %s"
                                     % (r["sample"], r["atac_path"]))
            elif (not os.path.isdir(r["atac_path"]) and not args.dependency
                  and not (args.mode == "both" and r["sample"] in c2v_samples)):
                raise SheetError("atac_path not found for %s: %s" % (r["sample"], r["atac_path"]))

    os.makedirs(logs_dir, exist_ok=True)
    env_file = os.path.join(batch_dir, "env_setup.sh")
    with open(env_file, "w") as f:
        f.write("# generated by submit_batch.py from slurm.env_setup in the config\n")
        f.write((slurm.get("env_setup") or "") + "\n")
    sub = Submitter(args.dry_run, logs_dir, env_file)
    print("run %s | mode %s | output %s%s" % (run_name, args.mode, out, " | DRY RUN" if args.dry_run else ""))

    # ---- chrom2vec
    c2v_jobs = {}
    if do_c2v:
        use_sing = str(cfg["singularity_config"]["use_singularity"])  # main.py passes this string to bash
        bind = cfg["singularity_config"]["bind_path"]
        resources = resolve(pc["resources_path"])
        rc = cfg["resource_config"]
        peaks = os.path.join(resources, rc["atac_peaks"])
        non_peaks = os.path.join(resources, rc["atac_non_peaks"])
        index_root = os.path.join(resources, rc["hisat2_index"])

        todo = [s for s in c2v_samples
                if args.force or not os.path.exists(os.path.join(c2v_out, s, C2V_FINAL))]
        for s in c2v_samples:
            if s not in todo:
                print("  skip chrom2vec %s: %s exists (use --force to rerun)" % (s, C2V_FINAL))

        setup_job = None
        need_setup = todo and not (os.path.isdir(os.path.join(index_root, rc["assembly_name"]))
                                   and os.path.isfile(peaks))
        if need_setup:
            print("shared resources missing -> one setup job before the samples")
            setup_job = sub.submit("chrom2vec_setup", SETUP_SBATCH,
                                   [use_sing, bind, MODULE_PATH, index_root, rc["assembly_name"], peaks, non_peaks],
                                   sbatch_opts(slurm.get("setup")))
        for s in todo:
            task_cfg = {
                "pipeline_config": {"run_name": s, "fastq_files": c2v_samples[s], "output_path": c2v_out,
                                    "module_path": MODULE_PATH, "resources_path": resources},
                "singularity_config": {"use_singularity": use_sing, "bind_path": bind},
                "resource_config": rc,
            }
            path = write_yaml(os.path.join(batch_dir, "configs", "chrom2vec_%s.yaml" % s), task_cfg)
            c2v_jobs[s] = sub.submit("c2v_" + s, C2V_SBATCH, [path], sbatch_opts(slurm.get("chrom2vec")),
                                     deps=[setup_job] if setup_job else [])
        if args.mode == "both":
            extra = sorted(set(c2v_samples) - {r["sample"] for r in inf_rows})
            if extra:
                print("note: no inference rows for %s (chrom2vec only)" % ", ".join(extra))

    # ---- chromnitron: one job per sample/CAP pair
    for r in inf_rows:
        s = r["sample"]
        for cap in r["caps"]:
            task_name = "%s_%s" % (s, cap)
            in_dir = os.path.join(batch_dir, "inputs", task_name)
            os.makedirs(in_dir, exist_ok=True)
            with open(os.path.join(in_dir, "celltype.txt"), "w") as f:
                f.write(s + "\n")
            with open(os.path.join(in_dir, "cap.txt"), "w") as f:
                f.write(cap + "\n")
            with open(r["locus_bed"]) as src, open(os.path.join(in_dir, "locus.bed"), "w") as dst:
                dst.write(src.read())

            task_cfg = {k: copy.deepcopy(cfg[k]) for k in ("model_resource", "input_resource", "inference_config")}
            ic = task_cfg["inference_config"]
            ic["input"].pop("default_locus_bed", None)
            ic["input"].update({"root": in_dir, "locus_list_path": "locus.bed",
                                "celltype_list_path": "celltype.txt", "cap_list_path": "cap.txt"})
            ic["output"]["path"] = infer_out
            res = task_cfg["input_resource"]
            res["root"] = resolve(res["root"])
            task_cfg["model_resource"]["root"] = resolve(task_cfg["model_resource"]["root"])
            path = write_yaml(os.path.join(batch_dir, "configs", "chromnitron_%s.yaml" % task_name), task_cfg)

            link = os.path.join(res["root"], res["atac"], s + ".zarr")
            dep = ([c2v_jobs[s]] if s in c2v_jobs else []) + list(args.dependency)
            sub.submit("infer_" + task_name, INFER_SBATCH, [path, r["atac_path"], link],
                       sbatch_opts(slurm.get("chromnitron")), deps=dep)

    print("configs and logs: %s" % batch_dir)


if __name__ == "__main__":
    main()
