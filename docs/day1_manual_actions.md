# Day 1 manual actions and local setup

- Date issued: 2026-08-20
- Technical owner: Habib
- Scope: actions that require the student's Windows account, university
  authority, another person, physical access or purchasing authority
- Hardware purchase authorised: **no**
- Local machine recording authorised: **no**

Codex can maintain repository files, code, tests, analyses and reproducible
artifacts. It cannot truthfully complete the human or physical actions below.
Evidence should be retained as a screenshot, saved message, document, command
output or meeting note rather than reported as “done” without proof.

## A. Required now

### A1. Make Python 3.12 available in the user's PowerShell

**Evidence received 2026-08-20:** Python 3.12.10. This version satisfies the
repository constraint. No Python upgrade is required.

The Codex session found Git, VS Code and Node.js, but neither `python` nor `py`
was available on the ordinary Windows PATH. Use the official
[Python Windows downloads](https://www.python.org/downloads/windows/) page to
install a 64-bit CPython 3.12.x release or Python Install Manager. Do not
install Python 3.13/3.14 for this repository because `pyproject.toml` currently
requires `>=3.12,<3.13`.

During installation, enable the option that makes Python available on PATH as
described in the official
[Python on Windows documentation](https://docs.python.org/3.12/using/windows.html).
Then close and reopen PowerShell and run:

```powershell
python --version
python -m pip --version
```

The accepted result is Python `3.12.x`. If only `py` is available, run
`py -3.12 --version` and report that output before changing repository
commands.

### A2. Create a repository-local virtual environment

**Evidence received 2026-08-20:** the repository contains a `.venv` created
from Python 3.12.10, and the student reported `Ran 53 tests` followed by `OK`.
This is accepted for the Day 1 gate. Report the exact error if the environment
later stops launching; do not recreate it during a dataset or experiment run.

After Python works, from the repository root run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip --version
python -m unittest discover -s tests -v
```

No ML or audio packages are required on Day 1. Do not install PyTorch,
TensorFlow, librosa, ONNX Runtime or random tutorial packages yet. Dependencies
will be selected and pinned when their first approved task requires them.

If PowerShell blocks activation, report the exact error. Do not change the
machine-wide execution policy without reviewing the scope first; the
environment's Python can also be invoked directly as
`.\.venv\Scripts\python.exe`.

### A3. Record available storage in the user's own PowerShell

**Evidence received 2026-08-20:** C: has 34,084,585,472 bytes free (about
31.7 GiB). This is adequate for the current decoded-audio audit, but storage
must be rechecked before acquiring another dataset or creating large caches.

Run:

```powershell
Get-PSDrive -Name C | Select-Object Name,Used,Free
```

Save the output. The Codex sandbox could not obtain a reliable current value.
Do not delete the verified archive, extracted audio or manifest to make space
without a reviewed backup/retention decision.

### A4. Confirm the registered team and assessment model with the supervisor

**Partially evidenced 2026-08-20:** the completed proposal proforma identifies
Group 04 and three listed students. It does not contain a supervisor
field, assessment decision, responsibility mapping or reproduction rule.
Questions 2-5 below therefore still require supervisor evidence.

Ask the supervisor in writing:

1. Are Habib Rehman, Shardha Bai and Hassan Ahmed the final registered team?
2. May Habib remain technical lead and primary implementer if participation is
   unequal?
3. Which work must each registered member personally demonstrate or defend?
4. Is another team member required to reproduce principal results, or will the
   supervisor accept another recorded independent-review arrangement?
5. Must role allocation or individual contribution evidence be submitted?

Save the reply or a dated meeting note. Do not claim that a teammate reviewed,
implemented or reproduced work until it actually happened.

### A5. Obtain official academic administration evidence

**Partial evidence received 2026-08-20:** the proposal proforma gives a
submission deadline/date of 2026-08-20, and the student reports it was
submitted. No portal receipt or department acknowledgement was supplied. The
presentation, thesis and viva evidence below remains required.

Request and save, when available:

- official initial seminar date, time limit, slide/rubric rules and submission
  method;
- Semester 7 and final Semester 8 presentation dates/rubrics;
- thesis/viva deadline and official thesis template;
- citation style, plagiarism process, forms and submission/binding rules.

The internal month plan continues while these dates are TBC; no date should be
guessed.

## B. Recommended backup action

**Repository verified 2026-08-20:** `iam-habib-rehman12/ARGUS` exists, is
private, empty and owned by the student account. No local remote has been added
and no commit has been pushed. Publication requires an explicit push request
after the reviewed Day 1 alignment changes pass.

Create a private empty GitHub repository only if
the supervisor/university permits private cloud storage of the source and
governance metadata. Do not upload raw MIMII audio, archives, generated feature
caches or model binaries. Send Codex the remote URL before adding or pushing a
remote so the exact tracked content can be reviewed first.

## C. Required learning before Day 5

Use “learn just enough -> inspect -> test -> explain”. Habib should be able to
explain, without reading notes:

1. anomaly detection versus exact fault diagnosis;
2. normal-only training and why test anomalies cannot enter training;
3. source domain, target domain and domain shift using a pump-audio example;
4. file/recording/window lineage and why random window splitting leaks data;
5. validation/calibration versus the protected final test;
6. ROC-AUC, pAUC, false-positive rate and false alarms per hour at an intuitive
   level;
7. why Days 2-4 are evidence even though no model was trained;
8. the ESSENTIAL/RESEARCH/PRODUCT/STRETCH/NON-GOAL hierarchy.

A focused two-to-three-hour review is enough for Day 1. Do not study an entire
deep-learning course before the decoded-audio audit.

## D. Explicitly deferred

Do not yet:

- purchase a Raspberry Pi, microphone, audio interface or accelerator;
- install FFmpeg solely because it may be useful later;
- install ML/audio packages before the audited pipeline requirements are
  frozen;
- collect local machine recordings;
- run unsafe machinery or create abnormal conditions;
- build the dashboard/backend;
- train a model;
- create a random-window data split;
- push datasets or generated artifacts to GitHub/cloud storage.

Hardware selection begins only after the PSD hardware-purchase gate: a laptop
research MVP and portable exported model must exist and approximate compute and
memory requirements must be measured.

## E. Evidence still required

Return when available:

- supervisor response or “requested on DATE, awaiting response”;
- available official presentation/thesis documents;
- department/portal receipt for the proposal, if one exists; and
- explicit authorization before Codex publishes the reviewed repository.
