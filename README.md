# Query Routing for Energy-Aware RAG

Experiment pipeline and routing models for the thesis *Dynamic RAG under Energy Constraints*.

## Pipeline

```
1-setup       Download HotpotQA, load documents and queries
2-performance Measure energy and latency across 8 configurations (1'200 queries x 8 configs)
3-quality     Evaluate answer quality (RAGAS: factual_correctness, faithfulness)
4-prefeatures Extract pre-execution query features (23 features)
5-label       Create oracle routing labels from quality thresholds
6-data        Aggregate sessions into a single dataset
8-routing     Train and evaluate routing strategies (E1-E7)
```

## Related repositories

- [lkc-llm](https://github.com/CITI-KnowledgeManagementSystem/lkc-llm/tree/query-routing) -- RAG application (branch `query-routing`)
- [infra](https://github.com/CITI-KnowledgeManagementSystem/infra/tree/query-routing) -- energy measurement infrastructure (branch `query-routing`)
- [thesis-report](https://github.com/vierui/thesis-report) -- thesis document
