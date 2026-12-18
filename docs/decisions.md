# Zomato Order Intelligence Platform · Part E decisions and risk register

## ETA model

**Context.** Part B compared linear, regularized, nearest-neighbour and tree models on the same validation split.

**Decision.** Serve the selected ElasticNet with alpha 0.01 and l1 ratio 0.9.

**Consequence.** Its validation RMSE was 5.410 minutes. Log that historical uncertainty scale alongside predictions.

## Cancellation threshold

**Context.** Part B assigned INR 120 to a missed cancellation and INR 15 to an unnecessary flag.

**Decision.** Keep the saved 0.10 cutoff. Use 0.12 to route the highest-risk orders to a human call, based on the Stage 2 sweep.

**Consequence.** Staff can triage cases by risk. False positives create contact burden, and people remain responsible for cancellation decisions.

## Shared feature pipeline

**Context.** A separate implementation in the API could calculate a different feature vector for the same order.

**Decision.** Call the saved pipelines directly. Their first transformers contain the original feature builder and training-only restaurant frequency counts.

**Consequence.** Offline and online prediction use the same fitted preprocessing. The restaurant lookup remains a serving dependency.

## Support assistant

**Context.** The policy index and optional language models are local resources.

**Decision.** Use the saved Part D retriever and cosine threshold. Serve retrieved policy text when the local generator is unavailable. Refuse when retrieval resources are unavailable.

**Consequence.** The predictive APIs remain usable while support coverage depends on the local policy index and its matching encoder.

## Prediction logs

**Context.** Aggregate operational monitoring needs safe outcomes and timings. Raw identifiers and support text could expose linked customer data.

**Decision.** Log allowlisted outcomes, scores and timings. Omit request fields, identifiers and support text.

**Consequence.** The log supports operational monitoring. Joining predictions to live outcomes would need a separately governed data source.

## Risk register

| Risk | Impact | Mitigation | Residual risk |
| --- | --- | --- | --- |
| Training-serving skew | Prediction inconsistency | Saved pipeline and five-row equality check | Restaurant lookup contents can change |
| Data drift | Model quality decays | KS, PSI and investigation triggers | Label and concept drift can occur before detection |
| Missed cancellations | Operational loss | Cost-sensitive cutoff and follow-up policy | Low-score cancellations remain |
| Excessive cancellation flags | Unnecessary contacts | Confirmation and human call tiers | Contact burden and intervention effect are unmeasured |
| City performance differences | Uneven outcomes | Per-city metrics and more labelled city orders | Small sample counts make estimates variable |
| Incorrect support answers | Misleading policy guidance | Retrieval threshold, grounding, sources and output filter | Retrieval can select an incomplete policy |
| Prompt injection | Inappropriate output | Input guards and verification against a Part D example | Novel attempts can bypass rule-based detection |
| Personal data exposure | Privacy and linkage risk | Fixed log fields and filtered support answers | The output guard can miss unexpected formats |
| Local model unavailable | Reduced assistant coverage | Retrieved policy fallback or documented refusal | The local index and matching embedder still need to be available |

