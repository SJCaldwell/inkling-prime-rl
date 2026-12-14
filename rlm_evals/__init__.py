"""Local benchmark harness for the Recursive Language Models (RLM) paper evaluations.

Drives unmodified headless `prime-agent` across the benchmarks in Zhang, Kraska & Khattab
("Recursive Language Models", arXiv:2512.24601v3):
  - s_niah: Synthetic RULER-style single needle-in-a-haystack (O(1))
  - oolong: OOLONG trec_coarse semantic aggregation (O(N))
  - oolong_pairs: All 20 Appendix D.1 pairwise aggregation queries (O(N^2), F1)
  - codeqa: LongBench-v2 Code Repository Understanding (MCQ)
  - browsecomp_plus: BrowseComp-Plus offline multi-hop corpus QA (optional shard)
"""
