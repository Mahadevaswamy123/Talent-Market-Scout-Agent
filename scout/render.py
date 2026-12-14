"""Turn a MarketBrief into readable Markdown."""
from scout.schemas import MarketBrief


def render_markdown(brief: MarketBrief) -> str:
    rec, notes = brief.recommendations, brief.run_notes
    lines = [f"# Talent Market Brief: {brief.role}, {brief.location}", "",
             "## Summary", brief.summary, "",
             f"## Hiring outlook: {brief.hiring_outlook.rating}", brief.hiring_outlook.reason, "",
             "## Insights"]
    for insight in brief.insights:
        lines.append(f"- **[{insight.confidence}]** {insight.statement} "
                     f"*(based on {insight.postings_behind} postings)*")

    lines += ["", "## Recommendations", f"- **Suggested job title:** {rec.suggested_title}"]
    if rec.salary_band:
        band = rec.salary_band
        lines.append(f"- **Salary band:** {band.currency} {band.low:,} - {band.high:,} per year")
    else:
        lines.append("- **Salary band:** not enough disclosed pay to recommend one")
    lines.append("- **Lead the job description with:** " +
                 (", ".join(rec.top_skills) if rec.top_skills else "n/a (no skills data)"))

    lines += ["", "## Run notes",
              f"- Postings fetched: {notes.postings_fetched}; analysed as relevant: {notes.postings_analysed}"]
    if notes.questions_and_answers:
        lines.append("- Clarifying questions:")
        lines += [f"  - Q: {qa.question}  \n    A: {qa.answer}" for qa in notes.questions_and_answers]
    else:
        lines.append("- Clarifying questions: none needed")
    if notes.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes.assumptions]
    if notes.warnings:
        lines.append("- Warnings:")
        lines += [f"  - {w}" for w in notes.warnings]
    return "\n".join(lines) + "\n"
