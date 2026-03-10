# HotPot Hybrid Router Outcomes Map (Updated with Model 34)

## Scope
Hybrid-only routing space: `C3, C5, C6, C7`.
Metrics tracked: `config_acc`, `config_f1_macro`, `pass_rate`, `mean_energy_j`.

## Baseline anchors
- `Static C3`: acc `0.5238`, f1_macro `0.1719`, pass `0.3628`, energy `324.0 J`
- `Static C6`: acc `0.2986`, f1_macro `0.1150`, pass `0.4095`, energy `434.9 J`
- `Static C7`: acc `0.0834`, f1_macro `0.0385`, pass `0.4187`, energy `1786.3 J`
- `Oracle`: pass `0.5988`, energy `611.9 J`

## Best observed policies by objective (models 40-44)
- Best `config_acc` among learned policies:
  - `Threshold LogReg theta=0.30` (model 40): acc `0.5213`, f1_macro `0.1857`, pass `0.3636`, energy `344.3 J`
- Best `config_f1_macro` among learned policies:
  - `Probe41 query_plus_probe RF` (model 41): acc `0.4178`, f1_macro `0.2851`, pass `0.3937`, energy `613.9 J`
- Best `pass_rate` among learned policies:
  - `Selective XGB lambda=0.50 m=0.15 p=0.60 -> C7` (model 42): pass `0.4220`, but acc `0.1701`, f1_macro `0.1373`, abstain `0.764`

## Model 34 findings added to map

### 1) Signal inventory (feature importance)
Top features by mean absolute correlation across analyses:
1. `q_has_logical_operator` (`0.0816`)
2. `q_multi_entity` (`0.0574`)
3. `q_is_definition` (`0.0530`)
4. `q_content_word_ratio` (`0.0507`)
5. `q_emb_sim_gap_top1_top2` (`0.0473`)
6. `q_ner_count` (`0.0467`)
7. `q_has_date_entity` (`0.0458`)
8. `q_has_number_entity` (`0.0446`)

### 2) Directional effects (most actionable)
- **Reranking helps** more when `q_emb_sim_gap_top1_top2` is high.
- **Reranking helps** more when `q_has_date_entity=1`.
- **C7 over C6** is favored when `q_multi_entity=1` and NER complexity is high.
- **C3 over C6/C7** is favored more often for `has_code=1` and some logical-operator-heavy cases.

### 3) Cluster profile implications
Model 34 cluster profiling gives a mixed regime:
- Clusters preferring `C6`: 3/7 clusters (mostly medium-cost, medium/high FC)
- Clusters preferring `C7`: 3/7 clusters (higher FC but very high energy)
- Cluster preferring `C3`: 1/7 cluster (small support)
This supports a **C3 default with conditional C6/C7 escalation**.

### 4) Rule-gate sweep from Model 34 signals
Saved in `34-rule_gate_sweep.csv`.
Best practical rules:
- `logical_op->C3 else C6`: acc `0.4862`, f1_macro `0.2530`, pass `0.3903`, energy `372.7 J`
- `date->C6`: acc `0.5079`, f1_macro `0.2324`, pass `0.3862`, energy `341.9 J`
- `C3->C6 if q_emb_sim_gap_top1_top2>0.0552`: acc `0.4729`, f1_macro `0.2356`, pass `0.3962`, energy `354.9 J`

These rules do **not** beat `Static C3` on raw accuracy, but they improve class-balance F1 and pass rate at modest energy cost.

## Thesis framing (actionable gains)
1. Raw oracle-class prediction from query-only features remains weak.
2. Correlation-driven rules from model 34 provide a stable, interpretable middle ground.
3. Best deployment candidates:
   - Accuracy-preserving: model 40 `Threshold LogReg theta=0.30`
   - Balanced quality/energy: model 44 `Cluster44 utility lambda=0.25`
   - Quality-first: model 41 `query_plus_probe RF`
4. Recommended productization pattern:
   - Default `C3`
   - Escalate to `C6` on rerank-help signals (`date entity`, high embedding-gap)
   - Escalate to `C7` only on high-confidence multi-entity hard cases

## Caveats observed while running model 34
- Multiple runtime warnings (overflow/CPU-info) appeared during clustering/correlation but outputs completed and were saved.
- Decision-tree rule supports are tiny in `34-decision_tree_rules.csv`, so those extracted rules are lower-confidence than the correlation and sweep results.
