# Planning and research questions

`research/planning.py` converts the highest-priority open gaps into
`research_questions` using fixed templates per gap category. Each question
records: the question text, objective, related proteins, target endpoint,
accepted evidence types, sources, expected output, measurable success
criteria, a retrieval budget (`max_searches`, `max_publications`), the exact
search queries to run, priority (inherited from the gap) and rationale.

Questions move `planned → executed → answered|inconclusive`. An LLM
(supervisor/researcher roles) may propose advisory queries, but execution uses
the deterministic planned queries and budgets — model output can widen recall
only through the same bounded, recorded path.
