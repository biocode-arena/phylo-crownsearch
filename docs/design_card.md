# Design card: crownsearch (phylo)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| fasttree | 0.535 | 0.714 |
| raxml-ng-fast | 0.634 | 0.643 |
| veryfasttree | 0.535 | 0.714 |
| iqtree-fast | 0.792 | 0.857 |
| veryfasttree-cuda | 0.535 | 0.714 |

iqtree-fast explains the largest share of this tool's components alone (0.857).

## Outside the library

RUS is 0.000: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 4 unmapped items as explained gives RUS 0.000; counting them as unexplained gives 0.250.

The reference tools score 0.000 to 0.139 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: fasttree 0.000, raxml-ng-fast 0.083, veryfasttree 0.000, iqtree-fast 0.139, veryfasttree-cuda 0.000. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.000, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Every component is explained by at least one reference tool.

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| topology_search | After model fitting on the first tree, eligible inputs receive a second distance-based start under that fitted model; one refinement sweep is compared with the saved first tree before the selected tree continues through the shared search. | No family/method fits this dependent, conditional second-start comparison: independent_multi_start requires independent searches and comparison of final trees, while difficulty_adaptive_multi_start requires predicted dataset difficulty. The joining algorithm itself is already mapped in starting_tree. |
| parameter_optimisation | Gamma shape is fitted by a coarse grid followed by shrinking multiplicative coordinate proposals, and DNA exchangeabilities are fitted in coordinate passes using multiplicative proposals with branches fixed. | No family/method fits: univariate_search is the relevant family but neither of its methods describes grid-assisted coordinate stepping; there is no Brent bracket update or Newton derivative calculation for these parameters. The golden-section comment is contradicted by the extracted execution. |
| parameter_optimisation | Model fitting follows an initial NNI/branch sweep and can recur once during a later search round, with intervening topology and branch sweeps and final branch-only polishing. | No family/method fits the schedule literally: alternating_rounds requires repeated branch/model optimization rounds terminated by a score-gain threshold, whereas this is an initial fit with one conditionally scheduled refit. Iteration counts and time thresholds are not separate components. |
| model_selection | The protein model automatically chooses between its current frequencies and an empirical count vector by comparing fixed-tree, fixed-branch likelihoods. | No family/method fits: the comparison uses unpenalized likelihood, without an information criterion or a hierarchical likelihood-ratio test. This is the model-choice role of the same empirical-frequency proposal mapped under substitution_model, not continuous maximum-likelihood frequency estimation. |

Slots in which the mapping found no component: model_selection, branch_support.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 277 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 01774f69d309.
- Reference library: phylo_sota_v1 (fasttree, raxml-ng-fast, veryfasttree, iqtree-fast, veryfasttree-cuda).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
