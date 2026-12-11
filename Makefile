# CROSS-AD: build, test and run the whole pipeline.
#   make install   create .venv and install requirements.txt
#   make test      unit + reproducibility tests (no data access needed; run by GitHub Actions)
#   make reproduce README tables, headline numbers and figures from results/ + released-model demo
#   make predict IN=features.csv OUT=predictions.csv   score participants with models/crossad_final.json
#   make all       data -> features -> train -> interpret -> export-models -> report (needs BrainLat access)
# On the BU SCC, `make PY=python test` uses the loaded modules instead of .venv
# (module load python3/3.10.12 pytorch/1.13.1). Every setting lives in configs/*.yaml.

VENV    ?= .venv
PY      ?= $(VENV)/bin/python
# CNN encoders run on DEVICE; use DEVICE=cpu without a GPU (slower)
DEVICE  ?= cuda:0
JOBS    ?= 4
# CPU-only PyTorch wheel (used by CI); leave empty for the default wheel
TORCH_INDEX ?=

PAIRED   := configs/paired_config.yaml
PRETRAIN := configs/pretrain_config.yaml
EEGV2    := configs/eegv2_config.yaml
# data and work folders, read from the configs so they are set in one place
BRAINLAT := $(shell awk '/^  root:/{print $$2}' $(PAIRED))
DS004504 := $(shell awk '/^  ds004504_root:/{print $$2}' $(EEGV2))
PT_WORK  := $(shell awk '/^  work:/{print $$2; exit}' $(PRETRAIN))

RUN := PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 $(PY) -m

.PHONY: help install test reproduce predict data features train interpret export-models report all clean-venv

help:
	@grep -E '^#   make' Makefile | sed 's/^#   //'

install: $(VENV)/.installed
$(VENV)/.installed: requirements.txt
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(if $(TORCH_INDEX),$(VENV)/bin/pip install torch==1.13.1 --index-url $(TORCH_INDEX))
	$(VENV)/bin/pip install -r requirements.txt
	@touch $@

test:
	$(PY) -m pytest

# ---- 0. no data needed: rebuild every README number from the committed aggregate results,
#         then check that the released model parameters load and reproduce their export
reproduce:
	$(RUN) crossad.final.tables
	$(RUN) crossad.final.predict --example

predict:
	$(RUN) crossad.final.predict --input $(IN) --out $(OUT)

# ---- 1. data: BrainLat (Synapse token in ~/.synapseConfig) and OpenNeuro ds004504 (public S3)
data:
	$(PY) -m pip install --quiet synapseclient
	$(RUN) crossad.data.fetch_brainlat_all --dest $(BRAINLAT)
	aws s3 sync --no-sign-request --no-progress s3://openneuro.org/ds004504 $(DS004504)
	$(RUN) crossad.data.verify_ds004504 --bids-dir $(DS004504) --out processed/ds004504_verification.csv

# ---- 2. cleaning + features: paired cohort, unpaired pools, EEG v2 common montage
features:
	$(RUN) crossad.paired.paired_audit        --config $(PAIRED)
	$(RUN) crossad.paired.paired_eeg_features --config $(PAIRED)
	$(RUN) crossad.paired.paired_mri_features --config $(PAIRED)
	$(RUN) crossad.pretrain.pretrain_cohorts  --config $(PRETRAIN)
	$(RUN) crossad.paired.paired_eeg_features --config $(PAIRED) --cohort $(PT_WORK)/eeg_pool.csv \
	    --work $(PT_WORK) --id-col participant --out $(PT_WORK)/eeg_pool_features.csv
	# SynthSeg on the MRI pool (slow: on the SCC use jobs/pretrain_synthseg.qsub, a 20-task array)
	$(RUN) crossad.paired.paired_mri_features --config $(PAIRED) --cohort $(PT_WORK)/mri_pool.csv --shard 0/1
	$(RUN) crossad.paired.paired_mri_features --config $(PAIRED) --cohort $(PT_WORK)/mri_pool.csv \
	    --work $(PT_WORK) --collect-only
	mv $(PT_WORK)/mri_features.csv $(PT_WORK)/mri_pool_features.csv
	$(RUN) crossad.eegv2.prepare --config $(EEGV2) --jobs $(JOBS)

# ---- 3. models: paired-only baselines, pretrain-then-fuse, EEG v2 grid, CNN / SSL encoders
train:
	$(RUN) crossad.paired.paired_train     --config $(PAIRED)
	$(RUN) crossad.pretrain.pretrain_train --config $(PRETRAIN) --jobs $(JOBS)
	$(RUN) crossad.eegv2.features_train    --config $(EEGV2) --jobs $(JOBS)
	$(RUN) crossad.eegv2.cnn --config $(EEGV2) --mode supervised --device $(DEVICE)
	$(RUN) crossad.eegv2.cnn --config $(EEGV2) --mode ssl        --device $(DEVICE)

# ---- 4. interpretation: error analysis, biomarker model, cross-site meta-analysis
interpret:
	$(RUN) crossad.eegv2.complementarity --config $(EEGV2)
	$(RUN) crossad.eegv2.interpret       --config $(EEGV2) --jobs $(JOBS)

# ---- 5. final models: retrain on all pools + all 25 pairs, write models/crossad_final.json
export-models:
	$(RUN) crossad.final.export_models --config $(EEGV2)

# ---- 6. HTML reports from the aggregate tables in results/ (no data access needed)
report:
	$(RUN) crossad.reports.make_pretrain_report --config $(PRETRAIN) --findings results/pretrain/findings.html
	$(RUN) crossad.reports.make_eegv2_report    --config $(EEGV2)    --findings results/eegv2/findings.html
	$(RUN) crossad.final.tables

all: data features train interpret export-models report

clean-venv:
	rm -rf $(VENV)
