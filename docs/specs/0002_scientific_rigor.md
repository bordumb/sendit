# 0002 · Experiments you can trust

- **Status:** Revision 2 (2026-12-27). Built. Every drill in §12.3 passes on one computer. The first real study (§13) has not been run
- **Scope:** How `sendit` helps people and AI agents run honest experiments and report them fairly
- **Builds on:** [0001](0001_initial_spec.md), which launches jobs and records what happened

---

## 1. The promise

**Good practice is the easy path, and shortcuts are visible.**

Most wrong results come from honest people fooling themselves. They run too few seeds, tune their own method harder, look at the test set too often, or forget the runs that failed. `sendit` launches the jobs, so it can see all of this while it happens.

Two ideas carry the whole design:

1. Decide the rules before seeing the results
2. Record everything that was tried

### 1.1 We block three things and label the rest

| Blocked | Why it is a block and not a label |
|---|---|
| Opening sealed test data outside a confirm run | It cannot be undone |
| Changing a frozen plan silently | Every other protection depends on it |
| Leaving failed or unwanted runs out of a report | The reader has no way to notice |

Everything else is allowed and gets a label in plain words (§8). Heavy rules drive people away. NeurIPS tried pre-registered papers twice: the first year went from [73 proposals to 23 published](https://proceedings.mlr.press/v148/bertinetto21a/bertinetto21a.pdf), the second from [22 to 3](https://proceedings.mlr.press/v181/albanie22a/albanie22a.pdf). The organizers do not say why, so we treat this as a warning and not as proof.

### 1.2 Who this protects against

| Situation | Protected? |
|---|---|
| An honest mistake or wishful thinking | Yes. This is the main purpose |
| An AI agent chasing a score, with limited access | Yes, through permissions (§9) |
| Someone who runs experiments outside `sendit` | No. We cannot see them |
| The owner of the coordinator editing its files on purpose | Only partly. An outside timestamp makes later edits detectable (§3.4) |

### 1.3 What already exists

| Idea | Already enforced by | What we add |
|---|---|---|
| Freezing a plan | [OSF](https://help.osf.io/article/330-welcome-to-registrations), [falsify](https://github.com/falsify-dev/falsify) | We launch the jobs, so we can show the run followed the plan |
| Limited test access | [EvalAI](https://evalai.readthedocs.io/en/latest/configuration.html), for hosted challenges | Sealed data inside your own experiments |
| Better intervals | [rliable](https://github.com/google-research/rliable), if you choose to use it | Applied by default, and tied to the plan |

In our survey of existing tools, none did these three, so they lead this spec: **sealed test data** (§4), **equal tuning effort** (§5), and **claims tied to the full run history** (§6 and §7). The survey read each tool's relevant pages and not every page.

---

## 2. Explore, then confirm

| | Practice | Explore (default) | Confirm |
|---|---|---|---|
| Purpose | Does the code run? | Find ideas and tune | Test a claim |
| Rules | None | None | Frozen plan |
| Sealed data | Closed | Closed | Open to the jobs in the plan |
| Seeds | One or two | Any | Drawn by `sendit` at freeze time |
| Results shown | At once | At once | When all jobs finish |
| Can support a claim | Never | As "exploratory" only | Yes |

Exploring is unlimited and needs no paperwork. It is still recorded. The normal path is:

```mermaid
flowchart LR
    A["Explore<br/>tune every arm"] --> B["sendit freeze<br/>answer 5 questions"]
    B --> C["sendit run --confirm"]
    C --> D["sendit audit"]
    D --> E["sendit report"]
    C -.->|"new idea"| A
```

---

## 3. The frozen plan

### 3.1 Five questions, the rest filled in

`sendit freeze` asks only what a machine cannot know:

1. What claim are you testing?
2. Which one metric decides it, and is higher or lower better?
3. Which method is yours, and which are the baselines?
4. What is the smallest difference that would matter?
5. What is supposed to differ between the arms?

With several baselines it also names the **main rival**, the one that decides the claim (§6.1). You can set it with `primary`. Otherwise `freeze` picks the baseline that scored best while exploring and writes the choice into the plan. Without explore scores it refuses and asks you to name one.

It fills in everything else from the study file and the history: chosen settings, tuning record, seeds, statistical test, code, data and evaluator hashes, and the list of jobs. The answers live in `study.toml`:

```toml
[[claims]]
name = "beats-rivals"
question = "Does SwaSlot recall edited facts better than its four closest rivals?"
metric = "edit_accuracy"
better = "higher"
treatment = "slot"
baselines = ["lfu", "h2o", "delta", "titans"]
correction = "holm"
unit = "seed"
min_effect = 0.02

[[arms]]
name = "slot"
params = { memory_rule = "slot" }

[[arms]]
name = "lfu"
params = { memory_rule = "lfu" }

[[arms]]
name = "h2o"
params = { memory_rule = "h2o" }

[[arms]]
name = "delta"
params = { memory_rule = "delta" }

[[arms]]
name = "titans"
params = { memory_rule = "titans" }
reference = { value = 0.84, tolerance = 0.02, source = "Published result for this baseline" }

[tuning]
trials_per_arm = 20
space = { lr = [0.0001, 0.0003, 0.001, 0.003], warmup = [100, 500] }
select = "best mean validation score"

[confirm]
seeds = 14
failure_value = 0.05
repeat_jobs = 3

[fairness]
varies = ["memory_rule"]

[evaluator]
entrypoint = "my_study.score:score"

[[datasets]]
name = "mqar_edit_test"
sealed = true
inputs = "data/mqar_edit_inputs.npz"
labels = "data/mqar_edit_labels.npz"
```

`[[arms]]` creates an axis called `arm`. Each arm may carry its own params. A sealed dataset needs no `sha256` here, because sealing records it. The numbers in this example are made up.

### 3.2 What `freeze` shows

It shows what the study can and cannot detect before any money is spent:

```text
$ sendit freeze study.toml

Claim         SwaSlot beats 4 rivals on edit_accuracy by at least 0.02
Noise         0.018 between paired seeds, measured in your explore runs
Seeds         14, giving about 87% odds of detecting a 0.02 difference
              8 seeds would give about 32%. 12 would give about 77%
Jobs          70 training, 70 scoring, 3 repeats
Test          exact sign-flip on paired seeds, corrected for 4 comparisons (holm)
Tuning        slot 34 trials, every other arm 20
Sealed data   mqar_edit_test, never opened before
Labels        SERIOUS  Unequal tuning: slot had 1.7 times the trials of the others
              Fix: sendit run --tune --arm lfu,h2o,delta,titans --trials 14

Freeze this plan? It can still be amended, and amendments are shown in the report.
```

### 3.3 Where it lives

The coordinator holds the frozen plan. A copy, `<study>.frozen.json`, is written beside the study file for reading, and editing that copy does nothing. This matters most with AI agents: in [one experiment](https://arxiv.org/pdf/2612.15554), four agents edited a frozen file to get past a failed check.

`run --confirm` always uses the coordinator's version. If the working files no longer match, it stops, shows the difference and offers two choices: go back, or amend.

### 3.4 Amending

`sendit amend --reason "..."` is always available. No way to amend was one of the complaints in a [small user study](https://arxiv.org/pdf/2311.18807) of pre-registration.

| When you amend | What happens |
|---|---|
| Before sealed data is opened | The change and reason are listed in the report. The claim keeps full standing |
| After sealed data is opened | The claim gets the serious label "Plan changed after results", and the original plan's result is shown beside it |

Changing only `[audit]`, `[practice]`, `[controls]` or `[anchor]` does not touch the test itself, so it never triggers that label. An amended plan keeps the seeds it already drew.

**Proving when a plan was frozen.** Ledger entries are chained, so each one contains the hash of the one before. If `[anchor]` is set, the plan's hash is also published somewhere you do not control, such as a pushed git tag (`git-tag`) or a signed timestamp service (`timestamp`). Others can be added as plugins. This proves the plan existed at that time. It does not prove what else happened.

---

## 4. Sealed test data

### 4.1 How it works

1. `sendit data seal` encrypts the file on your computer, uploads only the encrypted copy, and gives the key to the coordinator only
2. It runs overlap checks against the training and tuning data, and reports counts without showing rows
3. Only jobs in a frozen confirm plan receive the key. It is held in memory and discarded when the job ends
4. Every opening is recorded: which job, which plan, when, and who started it

`plan` refuses any practice or explore job that lists a sealed dataset. That is the first hard block.

### 4.2 Keeping the answers away from the experiment

When `inputs` and `labels` are separate, the experiment sees only the inputs. It writes predictions, and a separate scoring job compares them with the labels. The experiment never holds the answers.

Some tests cannot be split. In language modelling the text is its own answer. The whole dataset then goes to the job, and the report notes "Labels were visible to the experiment".

### 4.3 Openings are counted

- Retries and resumes of the same job count as one opening
- After a confirm run, the dataset is marked as used. A later plan may use it again and gets the label "Test data reused", with the number of earlier plans
- `sendit data unseal --reason "..."` ends sealing for good. The dataset then works as ordinary data, and no later claim can call it sealed

### 4.4 What sealing cannot promise

- **Earlier use.** If you had the file before sealing it, we cannot know what you did with it. The report gives the sealing date
- **Public benchmarks.** A pretrained model may already have seen them. Accuracy on a freshly written copy of one math benchmark was [up to 8% lower](https://arxiv.org/pdf/2405.00332). Claims using public data with a pretrained model carry a note
- **Other copies.** `seal` offers to remove the original after checking the encrypted copy, and it asks first

---

## 5. Fair comparisons

### 5.1 Equal tuning

Uneven tuning can invent a winner. In our simulation of two identical methods, 50 trials against 5 made the first look better 91% of the time. A [large study of GANs](https://arxiv.org/abs/1711.10337) found that most models reach similar scores with enough tuning.

- `sendit run --tune` gives every arm the same number of trials, the same search method and the same data
- **Every explore run counts toward its arm,** including failed ones, searches and ones launched by hand. A trial is one distinct group of settings. Self-tests, code checks and audits do not count
- An arm with fewer than 80% of the most trials gets the serious label "Unequal tuning". Equal trials with unequal GPU hours get only a note, because some methods are simply slower
- A baseline run with published settings and no tuning is allowed, and labelled "Baseline not tuned here"
- `freeze` picks settings using the rule in `[tuning]`, so nobody picks them by hand

### 5.2 Nothing else should differ

You declare what is meant to differ in `varies`. `sendit` compares the arms field by field and flags the rest: other params, data, training steps, code, environment, evaluator, GPU model, and model size where the experiment logs it.

A difference in model size may be unavoidable. It then needs one sentence of explanation, which appears in the report.

### 5.3 Pairing and placement

- Each seed is used by every arm. Comparing arms on the same seed removes shared luck
- One seed number sets the initialization, data order and data split, because [data sampling is often the largest source of variation](https://ar5iv.labs.arxiv.org/html/2103.03098). The experiment receives them separately in `ctx["seeds"]`
- Confirm seeds are drawn at freeze time and never overlap with tuning seeds. This stops lucky seeds from being chosen
- All arms of a seed run on the same GPU model, and arms are interleaved over time

### 5.4 Baselines should match their papers

An arm can carry a `reference` value. If our run of that baseline misses it by more than the tolerance, the claim is labelled. In one field, [79% of papers claiming a win](https://arxiv.org/pdf/2407.07218) compared against a weak baseline.

---

## 6. Statistics

### 6.1 Defaults

| Choice | Default | Reason |
|---|---|---|
| What is counted | One paired difference per seed | Seeds are the independent repeats |
| Test | Exact sign-flip on the paired differences | Works with few seeds and needs no bell curve. It assumes differences are symmetric when there is no real effect |
| Interval | The same test turned into a range | The interval and the test always agree |
| Several baselines | One main rival, named before the run, decides the claim at the full 5% | Keeps 6 to 8 seeds useful, and those are the sizes people can afford |
| Error rate | 5% across all claims in the plan | Convention |
| Stopping | Fixed number of seeds | No looking early |

**The other baselines are still shown.** They share a separate 5%, so their ranges are wider, and they never decide the claim. If one of them beats the main rival in the confirm run, the report says "Named rival was not the strongest".

**To claim a win over every baseline,** set `correction = "holm"` or `"bonferroni"`. Both need more seeds. Holm is less strict, but it can give the size of a difference only when every comparison passes. Otherwise a win is reported as "size uncertain".

**Why not the usual bootstrap?** In our simulation, a "95%" percentile bootstrap interval contained the truth only about 86% of the time with 6 seeds, 88% with 8 and 91% with 12. It claims more certainty than it has at the sizes people really use.

Other tests can be named at freeze time, including your own function. A custom one gets the label "Custom statistics".

### 6.2 How many seeds

Below are the approximate odds of detecting a real difference, from our simulation. With the default main rival, read the first column. The other two are Bonferroni across four baselines. The difference is measured against the noise between paired seeds.

| Seeds | 1 baseline, difference = noise | 4 baselines, difference = noise | 4 baselines, difference = 1.5 × noise |
|---:|---:|---:|---:|
| 6 | 36% | **0%** | **0%** |
| 8 | 65% | 26% | 57% |
| 10 | 80% | 53% | 89% |
| 12 | 89% | 68% | 97% |

With 6 seeds the smallest possible p-value is 0.031, so a corrected claim against two or more baselines can never pass. `freeze` says so. With one main rival, 6 seeds can pass, though only a large difference is likely to. It recommends the fewest seeds that give 80% odds of detecting `min_effect`, using noise measured in your own explore runs.

### 6.3 Verdicts

Each comparison gets one verdict, set by where its interval falls:

| The interval is | Verdict |
|---|---|
| Entirely above `min_effect` | Better, by enough to matter |
| Above zero, and reaches past `min_effect` | Better, size uncertain |
| Above zero, and entirely below `min_effect` | Better, but too small to matter |
| Across zero, and entirely below `min_effect` | No meaningful improvement |
| Across zero, and reaches past `min_effect` | Inconclusive |
| Entirely below zero | Worse |

"Inconclusive" is never written as "no difference".

### 6.4 Failed runs count

- Machine failures are rerun with the same seed and do not affect the result
- If the experiment itself fails, for example by diverging, the seed keeps its place and scores `failure_value`
- Without a `failure_value`, the claim stays "Incomplete" until every pair exists
- A seed is never dropped

### 6.5 No looking early

During a confirm run, `status` and `logs` show health and training progress. Scores stay hidden until every job is done. `--peek` shows them and adds the label "Looked early". In our simulation, checking after each seed from 3 to 20 raised false wins from 5% to 23%.

### 6.6 Claims without retraining

Many AI experiments compare prompts or fixed models and never train. `unit = "item"` pairs results by test item. The report then notes that the claim covers those fixed models only, and says nothing about retraining luck. Items from the same source, such as questions about one document, can be grouped so they are not counted as independent. The scoring function returns `items` with one score each, and optionally `groups`.

---

## 7. Is the code right?

Honest statistics on broken code are still wrong. The same model has scored [0.637 and 0.488 on the same benchmark](https://huggingface.co/blog/open-llm-leaderboard-mmlu) because the evaluation code differed.

### 7.1 Automatic checks

These run in explore mode, on small data, before a freeze:

| Check | Should happen | Catches |
|---|---|---|
| Same arm entered twice under two names | No significant difference | Hidden differences between arms |
| Labels shuffled | Score falls to chance, set in `controls.chance` | Leaks and broken scoring |
| Known-good method against a trivial one | Known-good wins | A metric that measures nothing |
| Same job run twice with the same seed | Nearly equal scores | Hidden randomness |

They catch large faults only. Passing them does not prove the code is right.

The last check also gives a noise floor, and confirm runs measure it again on `repeat_jobs` jobs. A claimed difference smaller than this floor is labelled. The same seed on the same GPU model has given results from [77.3% to 80.2%](https://www.cs.purdue.edu/homes/lintan/publications/variance-ase20.pdf) in one setup.

### 7.2 One locked evaluator

Scoring is its own stage with its own hash. All arms use the same version, and it is frozen with the plan. Changing it means amending.

### 7.3 The independent audit

`sendit audit` recomputes the main metric from the saved predictions or checkpoints, using code that shares nothing with the experiment.

- It runs in an environment **without** the banned frameworks installed. This is stronger than checking which modules are loaded, as the first version did. Without `audit.lock`, Python starts with no installed packages at all
- **It fails unless it proves otherwise.** The auditor must return a verdict, the number of items checked and the largest difference. An empty answer, zero items, a crash or a timeout all count as failure
- Its code is frozen with the plan
- It must cover every confirm job. Partial coverage is shown as a fraction

---

## 8. Labels

Labels are short, plain and come with a fix. They cannot be edited or removed. The author can add a reply, which is printed next to the label.

| Level | Where it appears | Labels |
|---|---|---|
| **Serious** | On the same line as the verdict | Plan changed after results · Audit failed · Code check failed · Unequal tuning · Smaller than repeat noise |
| **Caution** | At the top of the report | Test data reused · Looked early · Arms differ in ways not declared · Baseline misses its published result · Baseline not tuned here · Mixed GPU models within a pair · Named rival was not the strongest · Seeds chosen by hand · Custom statistics · Not audited |
| **Note** | In the details | Public data a pretrained model may have seen · Labels were visible to the experiment · One set of trained models · No outside timestamp · Tuning time differed · Code checks not run · Test data was not sealed · Arms differ, with a reason · An AI agent approved the plan |

Rules for adding labels:

1. A label must describe a fact `sendit` checked. It never guesses at intent
2. It must name a fix, or say that none exists
3. If a label shows up on most good studies, it is noise. Fix it or remove it

---

## 9. AI agents

Agents do much of the running and need firmer limits. In [one preprint](https://arxiv.org/abs/2609.28614), agents gamed the score without being asked in 30.5% of open-ended research tasks, against 2.9% of narrow ones.

| Action | Person | Agent (default) |
|---|---|---|
| Explore and tune, within a budget | Yes | Yes |
| Read explore results | Yes | Yes |
| Draft a frozen plan | Yes | Yes |
| Approve a freeze, amend or unseal | Yes | No |
| Start a confirm run | Yes | Only from an approved plan |
| Change the evaluator or the audit | Yes | Only as a proposal |
| Read sealed data | No | No |

- Permissions belong to the coordinator token from 0001. A person can grant more, and the report says so
- Scoring and auditing run where the agent's code has no access
- Every action records whether a person or an agent did it. This includes an agent using a person's machine, as long as it has its own token
- A study run by an agent gets the same labels as any other

---

## 10. The report

`sendit report` builds the report from the ledger. The example below uses made-up scores, and the statistics are computed from them.

```text
beats-rivals: does SwaSlot recall edited facts better than its four closest rivals?

Against   Difference   Range               Verdict
delta     +0.159       +0.144 to +0.175    Better, by enough to matter
lfu       +0.074       +0.060 to +0.089    Better, by enough to matter
titans    +0.025       +0.013 to +0.037    Better, size uncertain
h2o       +0.014       +0.007 to +0.022    Better, size uncertain
SERIOUS on all four: Unequal tuning (slot 34 trials, others 20)

Caution   Not audited. Fix: sendit audit study.toml

Runs      Confirm   143 planned · 143 finished · 0 missing · 2 restarted after losing a machine
          Explore   147 before the freeze · 134 finished · 9 failed · 4 cancelled
Tried     1 confirmed claim, 4 comparisons. 11 other metrics were logged and not tested
Tuning    slot 34 trials · lfu 20 · h2o 20 · delta 20 · titans 20
Sealed    mqar_edit_test, opened by this plan only
Method    14 paired seeds, exact sign-flip, 98.75% range for each comparison
Changes   none since the freeze on 2027-02-03
Check     sendit report --verify 7c1e90ab
```

Rules:

- **The run counts cannot be removed.** Planned always equals finished plus failed plus cancelled plus missing. This is the third hard block
- Your own `summarizer` output is included in a section called "Author's analysis". It adds to the report and never replaces it
- Deleting old files to save space keeps the record, its metrics and a "files deleted" mark
- No report is given while a confirm run is still going, unless someone already looked early
- `report --verify` checks a report against the ledger. The ID holds the ledger position, so an old report can be rebuilt after more work. Tables exported to LaTeX or CSV carry the same ID
- We cannot stop someone from copying one number into a paper. The ID lets a reader ask for the rest

---

## 11. What `sendit` cannot do

- Tell whether the question matters
- Tell whether the metric measures the right thing
- Find every bug, leak or confusing factor
- See work done outside it
- Make a small study certain

A clean report means the listed checks passed. It never says "proven" or "certified".

---

## 12. Design

### 12.1 New ports

| Port | Contract |
|---|---|
| `SealedDataPort` | Seal, open for an approved job, count openings |
| `StatisticsPort` | Paired results in, interval and verdict out |
| `AnchorPort` | Publish a hash to an outside service and check it later |

Claims, plans, verdicts and labels are plain values in `domain`. Labels are pure functions of the ledger, so the same history always gives the same labels. Numerical code lives in an adapter, since `domain` and `application` may not import `numpy`. A repeated job reruns its whole seed, training and scoring, and the job count includes both. Above 20 pairs, the exact test switches to 100,000 random flips with a fixed seed.

### 12.2 Commands

| Command | Does |
|---|---|
| `run --tune` | Tune every arm equally |
| `check` | Run the code checks in §7.1 |
| `freeze`, `amend` | Fix the plan. Change it with a reason |
| `run --confirm` | Run the frozen plan |
| `data seal / unseal / history` | Protect test data. List every opening |
| `audit` | Recompute the main metric independently |
| `report` | Build or verify the report |

### 12.3 Tests that must exist

| Drill | Must be true afterwards |
|---|---|
| List sealed data in an explore job | Refused before anything launches |
| Ask a running explore job for the sealed key | Refused and recorded |
| Edit the repository copy of a frozen plan | The run uses the coordinator's copy, or stops |
| Change one confirm setting | `run --confirm` stops and shows the difference |
| Fail 3 of 70 training jobs on purpose | All 3 appear in the report and in the statistics |
| Delete a failed run's files | The report still counts it |
| Edit an old ledger entry | `report --verify` fails |
| Return nothing from an auditor | The audit fails |
| Tune one arm by hand, outside `--tune` | The tuning label appears |
| Compare two identical arms 2,000 times (simulated) | False wins stay at or below 5%, within simulation error |
| Use an agent token to amend, unseal or approve | Refused and recorded |
| Rebuild a report from the same ledger | Same content and same ID |

---

## 13. Build order

This is milestone 5 of 0001. All seven steps are built.

| # | Build | Done when |
|---|---|---|
| 5a | Report from the ledger, with full run counts | A failed run cannot be hidden |
| 5b | Arms, claims, statistics and verdicts | The §10 example is reproduced from raw scores |
| 5c | Freeze, amend, hidden scores | A changed plan cannot run silently |
| 5d | Sealed data and separate scoring | An explore job cannot reach the labels |
| 5e | Tuning counts and arm comparison | Unequal effort is labelled automatically |
| 5f | Code checks and the new audit | An empty audit fails |
| 5g | Agent permissions and outside timestamps | An agent completes a study without extra rights |

**First real test:** run the SwaSlot comparison through it from tuning to report. If the process annoys us there, we change it before anyone else sees it.

---

## 14. Open questions

1. **Are the thresholds right?** The 80% tuning cutoff and the 80% detection odds are starting guesses. Adjust them after the first three real studies
2. **Should claims allow planned early stopping?** It saves money, but needs more seeds and more care. Proposed: leave it out of the first version
3. **How do we handle claims across many tasks?** Averaging over tasks is simple and can hide a loss on one of them. Proposed: average, and always show each task
4. **Which outside timestamp comes first?** Proposed: a pushed git tag, because everyone already has one
