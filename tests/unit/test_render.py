"""Plain-text rendering of answers, hits and ingestion reports for the CLI."""

from dataclasses import replace

from rag.evaluation.golden import QuestionType
from rag.evaluation.runner import Abstention, QuestionResult, RetrievalEvaluation, Scores
from rag.generate.answer import Answer, AnswerPart, Citation
from rag.ingest.pipeline import IngestReport
from rag.render import render_answer, render_evaluation, render_hits, render_ingest_report
from rag.retrieve.hits import Hit
from rag.retrieve.pipeline import Retrieval

AMARGOR = Citation("cafe/extracao.md#amargor", "Extração do café > Amargor", "Moa mais grosso")
MOAGEM = Citation("cafe/extracao.md#moagem", "Extração do café > Moagem", "moagem média")


def _answer(*parts: AnswerPart) -> Answer:
    return Answer(list(parts), "claude-opus-5-5", "end_turn", 900, 60, latency_ms=1200)


def test_cited_parts_get_numbered_markers_and_a_source_list() -> None:
    answer = _answer(
        AnswerPart("Moa mais grosso.", [AMARGOR]),
        AnswerPart(" Para o coado, média.", [MOAGEM]),
        AnswerPart(" De novo grosso.", [AMARGOR]),
        AnswerPart(" Fim."),
    )

    rendered = render_answer(answer)

    assert rendered.startswith(
        "Moa mais grosso. [1] Para o coado, média. [2] De novo grosso. [1] Fim."
    )
    assert '[1] cafe/extracao.md#amargor: "Moa mais grosso"' in rendered
    assert '[2] cafe/extracao.md#moagem: "moagem média"' in rendered


def test_answer_without_citations_has_no_source_list() -> None:
    assert "Sources" not in render_answer(_answer(AnswerPart("Não encontrei nas notas.")))


def _retrieval() -> Retrieval:
    hit = Hit(
        7,
        "cafe/extracao.md",
        "Extração do café",
        "Extração do café > Amargor",
        "Moa mais grosso\nou use água a 92 °C.",
        rank=1,
        score=0.0325,
        ranks={"dense": 2, "fts": 1},
    )
    timings = {"embed": 41.7, "fts": 2.1, "dense": 3.2, "fusion": 0.04}
    return Retrieval("café amargo", "hybrid", [hit], timings)


def test_hits_show_rank_score_source_and_a_one_line_preview() -> None:
    rendered = render_hits(_retrieval(), trace=False)

    assert "1. 0.0325  cafe/extracao.md#amargor" in rendered
    assert "Moa mais grosso ou use água a 92 °C." in rendered
    assert "ms" not in rendered


def test_trace_shows_each_hits_rank_in_every_list() -> None:
    assert "dense #2, fts #1" in render_hits(_retrieval(), trace=True)


def test_trace_adds_the_mode_and_the_timing_of_each_step() -> None:
    rendered = render_hits(_retrieval(), trace=True)

    assert "trace (hybrid): embed 41.7 ms, fts 2.1 ms, dense 3.2 ms, fusion 0.0 ms" in rendered


def test_ingest_report_summarises_counts_and_lists_failures() -> None:
    report = IngestReport(
        added=["a.md", "b.md"],
        updated=["c.md"],
        unchanged=3,
        failed={"x.md": "x.md: invalid YAML frontmatter"},
    )

    rendered = render_ingest_report(report)

    assert "added 2, updated 1, unchanged 3, deleted 0, failed 1" in rendered
    assert "x.md: invalid YAML frontmatter" in rendered


def test_evaluation_shows_overall_and_per_type_scores_and_the_misses() -> None:
    miss = QuestionResult(
        "q3",
        QuestionType.KEYWORD,
        ["ia/busca-hibrida.md#fusao-rrf"],
        ["corrida/treino.md#descanso"],
        hit=0.0,
        recall=0.0,
        reciprocal_rank=0.0,
    )
    evaluation = RetrievalEvaluation(
        results=[miss],
        overall=Scores(count=3, hit_at_k=2 / 3, recall=2 / 3, mrr=0.5),
        by_type={QuestionType.KEYWORD: Scores(1, 0.0, 0.0, 0.0)},
        skipped=1,
        abstention=Abstention(
            unanswerable=1, abstained_unanswerable=1, answerable=3, abstained_answerable=0
        ),
    )

    rendered = render_evaluation(evaluation)

    assert "all            3   0.667      0.667   0.500" in rendered
    assert "keyword        1   0.000      0.000   0.000" in rendered
    assert "abstained on 1 of 1 unanswerable (right) and 0 of 3 answerable (wrong)" in rendered
    assert "q3 (keyword): expected ia/busca-hibrida.md#fusao-rrf" in rendered


def test_an_abstained_search_says_no_passage_was_good_enough() -> None:
    abstained = replace(_retrieval(), abstained=True)

    assert "No passage reached the reranker's minimum score." in render_hits(abstained, False)
    assert "minimum score" not in render_hits(_retrieval(), trace=False)
