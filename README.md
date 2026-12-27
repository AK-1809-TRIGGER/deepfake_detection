# Audio deepfake detection — Django integration experiment

**Status:** learning/integration experiment, not a validated model or production service. The implementation was adapted from publicly available code; it is not presented as an independently developed or trained model. The exact upstream repository, revision, license and individual modifications still need to be documented. No model-quality metrics are claimed here.

## What is in this repository

- A Django service with a multipart upload endpoint, `POST /detection/analyze/` (field: `file`).
- Audio conversion using FFmpeg and feature extraction using TorchAudio.
- A ResNet18/BiGRU classifier definition and inference code loading an existing checkpoint.
- Experimental media, a database file and a checkpoint in the tracked tree. Their redistribution permissions have not been established.

## Before attempting a local run

Do not run or deploy this checkout as-is. The source expects Django, PyTorch, TorchAudio, TorchVision, FFmpeg, and a compatible, trusted checkpoint. The FFmpeg executable path is Windows-specific. Dependencies are not locked, the model's exact input preprocessing needs reconciliation with training, and no executable test suite or independently reproduced evaluation has been established.

Confirm the upstream license and the rights to every model/data artifact; verify the checksum and safe loading of any checkpoint; use a fresh local database and synthetic/consented samples. Move configuration secrets out of version control, disable debug mode, restrict uploads, and correct temporary-file retention and error handling before deployment.

An output label from this experimental classifier is not evidence of fraud; it has not been validated for operational or consequential decisions.

## Attribution

Adapted from public code. Attribution and rights are pending verification; no new license is asserted for the existing repository. Do not redistribute the code, weights or bundled media on the strength of this notice.
