# MindRec

A news click-ranking modeling and experimental framework built on MIND-small, studying representation adaptation, multi-source knowledge fusion, history aggregation, and sample-size stability.

## Data & Splits

**Impression**:
A single news recommendation page view shown to a **Reader**, pairing a **Reading History** with a list of **Candidate News** articles and their binary click labels.
_Avoid_: Session, row, sample

**Reader**:
An anonymous user whose past clicks form a **Reading History** across one or more **Impressions**.
_Avoid_: User, customer, account

**Reading History**:
The ordered list of previously clicked news articles stored as a static pre-period snapshot for an **Impression**; duplicate articles are preserved and the rightmost entries are treated as most recent.
_Avoid_: Click log, browsing trace

**Candidate News**:
A news article presented within an **Impression** to be ranked by predicted click propensity.
_Avoid_: Item, document, sample

**Development Pool (`development`)**:
The six-day labeled subset (2019-11-09 to 2019-11-14) designated for all exploration, training, tuning, and model selection.
_Avoid_: Dev set, training pool

**Train Split (`train`)**:
The first four days (2019-11-09 to 2019-11-12) of the **Development Pool**, used exclusively to fit models and learned preprocessing statistics.
_Avoid_: Training fold

**Validation Split (`val`)**:
The fifth day (2019-11-13) of the **Development Pool**, used for hyperparameter tuning, ablation comparison, and model selection.
_Avoid_: Dev split, tuning set

**Development Test Split (`test`)**:
The sixth day (2019-11-14) of the **Development Pool**, withheld from model selection for a single confirmatory temporal-generalization check after the method is frozen.
_Avoid_: Late val, late holdout, final test

**Mixed Holdout (`E1`)**:
The next-day (2019-11-15) final evaluation split containing both returning **Development Pool** **Readers** and unseen **Readers**, strictly unopened until all methods and hyperparameters are frozen.
_Avoid_: Eval 1, dev test, experiment E1

**Cold-Start Holdout (`E2`)**:
The next-day (2019-11-15) final evaluation split containing exclusively unseen **Readers** with zero overlap against both the **Development Pool** and **Mixed Holdout (`E1`)**, strictly unopened until all methods and hyperparameters are frozen.
_Avoid_: Eval 2, experiment E2

## Evaluation & Stratification

**Seen Reader**:
A **Reader** who appears in at least one **Impression** of the active **Train Split** (recomputed relative to the retained subset in **Nested Impression Subset** experiments).
_Avoid_: Old user, warm user

**Unseen Reader**:
A **Reader** with zero **Impressions** in the active **Train Split**.
_Avoid_: New user, cold user

**Nested Impression Subset**:
A training subsample retaining 15%, 35%, or 100% of complete **Impressions** (with all of their **Candidate News** intact) under a shared random seed such that 15% ⊂ 35% ⊂ 100%.
_Avoid_: Candidate subsample, random row split

## Modeling & Experiments

**Experiment Series (`M0`–`M7`)**:
The sequential ablation and model-comparison identifiers for Problem 2 and Problem 3, kept distinct from the final evaluation splits **Mixed Holdout (`E1`)** and **Cold-Start Holdout (`E2`)**.
_Avoid_: E0–E7

**Implicit 1-Hop Relation Matching**:
Estimating cross-entity relatedness between a **Reading History** article and a **Candidate News** article by comparing pairwise entity vector displacements against a pre-trained TransE relation dictionary without explicit knowledge-graph triples.
_Avoid_: Graph neural network, triple lookup
