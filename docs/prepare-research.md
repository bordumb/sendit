# Prepare parallel study work while results are pending

Write one JSON contract before viewing the outcome. Settle array names, dtypes, ordered axes, identifiers, denominators, acceptance tests and stop conditions with the study lead. Leave any unresolved decision open. This helper packages the design for four implementers. It cannot choose a follow-up, generate scientific logic, launch jobs or authorize a plan.

Save this toy example as `design.json`. Replace its content with your own agreed design. An empty list is valid for `prior_evidence` or `blind_files`. Use an empty axis list for a scalar.

```json
{
  "question": "Does serialization preserve the excluded fixture?",
  "contrasts": ["Compare original and restored values by row_id over all input rows."],
  "interface": {
    "row_id": {"dtype": "int64", "axes": ["row"]},
    "value": {"dtype": "float32", "axes": ["row", "feature"]}
  },
  "acceptance_tests": ["Require identical row IDs, shapes, dtypes and value bytes."],
  "stop_conditions": ["Stop on duplicate IDs, missing rows or mismatches."],
  "roles": {
    "model": {"task": "Write the fixture producer.", "files": ["src/demo/producer.py"]},
    "verifier": {"task": "Reconstruct rows independently.", "files": ["checks/replay.py"]},
    "scorer": {"task": "Compare bytes per row.", "files": ["src/demo/score.py"]},
    "analysis": {"task": "Recount all rows independently.", "files": ["checks/recount.py"]}
  },
  "prior_evidence": ["Earlier serialization protocol, section 2"],
  "blind_files": [],
  "next_options": {
    "Exact match": "Consider a second shape.",
    "Mismatch": "Investigate the first differing row."
  }
}
```

Run from the repository root with an output path outside the active bundle.

```sh
python scripts/prepare_research.py design.json /tmp/study-prep
python scripts/prepare_research.py design.json /tmp/study-prep --verify
```

The first command creates a fresh `packet/` under that path. Reusing a packet fails. Verification regenerates expected bytes in memory from the original contract and approved files. It checks the full file set, contract copy, shared brief, four task briefs and SHA-256 manifest. Verify before splitting work and again before integrating it. Retain the original on failure. Use a fresh output for a corrected design and obtain approval before amending a plan.

- Treat `prior_evidence` as opaque citations. The script never follows them. Only list reviewed, outcome-independent inputs in `blind_files`, relative to the contract directory. It reads those files for hashing and does not copy them. Keep the original inputs available. Paths must use plain relative names without links, dot components, spaces or reserved directories such as `exports`, `results`, `artifacts` and `data`. The author must check for leaks in the contract and input contents. Fingerprints detect drift and do not enforce blinding.
- Give each implementer `brief.md`, `contract.json`, the manifest and their role's Markdown file. Supply the approved workspace path, for example `.worktrees/cycle-time` for development. Role paths designate disjoint files relative to the intended study root. Prepare drafts separately until the coordinator creates the selected experiment with `sendit new`. Never modify active workflow inputs. Keep the verifier independent of model and scoring internals.
- Keep scientific review separate. Share verified evidence only when available, collect independent assessments and give the critic the last challenge. Preserve practice, smoke, resource updates, approvals and full verification. Time both previous result to first practice and previous result to launch, including failed attempts. Record earlier preparation effort separately.

## Optional handoff

Add a task to the current study's [local handoff](parallel-reviews.md). From a numbered study, this example uses the scripts in the same checkout. Supply a stable, reviewed contract outside active code before starting the handoff.

```toml
[prepare]
design = ["python", "../../scripts/prepare_research.py", "docs/notes/design.json", "{out}"]
```

The task writes to `{out}/packet/` and leaves the handoff log alone. Afterward use the same contract and the actual task output directory with `--verify`. Handoff checks its explicit command inputs at launch. The packet fingerprints additional blind files when it reads them.

## Catch a missing dimension before practice

Use the pre-agreed interface inside an excluded fixture test. Supply expected sizes independently. Include zero-length slices and exercise every schedule, even when training samples only a few. The check reads shape and dtype. It rejects missing or extra array names and missing axis sizes. It cannot detect exchanged axes of the same size, validate numerical values or prove the generator correct. Keep the independent reconstruction and numerical checks.

```python
import json
from prepare_research import check_fixture, prepare

packet = prepare(source, out, verify=True)
interface = json.loads((packet / "contract.json").read_bytes())["interface"]
check_fixture(interface, {"row_id": row_ids, "value": values}, {"row": 8, "feature": 32})
```

Run this test with the scripts directory on PYTHONPATH. In the toy contract above, row IDs must be int64 with shape (8,) and values must be float32 with shape (8, 32). Keep outcome-dependent checks outside the blind preparation step.
