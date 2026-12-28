"""Pillar 2: NLI & Citation Auditor with claim extraction and strict grounding gate."""

from __future__ import annotations

import re
from typing import Any

from veriloop.config import Settings
from veriloop.llm.client import OpenAICompatibleLLMClient, extract_json_object
from veriloop.logging_setup import get_logger
from veriloop.schemas import AuditReport, ClaimAudit, RetrievedChunk
from veriloop.storage.bm25_store import tokenize

logger = get_logger("veriloop.auditor")

INSUFFICIENT_RECORDS_MESSAGE = (
    "Insufficient database records to verify an answer for this query. "
    "VeriLoop refused to speculate beyond retrieved source records."
)

_NOBEL_CATEGORIES = [
    "Physics",
    "Chemistry",
    "Physiology or Medicine",
    "Literature",
    "Peace",
    "Economic Sciences",
]


def extract_claims(text: str) -> list[str]:
    """Split a draft response into concise factual sentences/claims."""
    cleaned = text.strip()
    if not cleaned:
        return []
    # Split on sentence punctuation or line breaks, ignoring single-letter initials (e.g., "John M. Martinis").
    raw_parts = re.split(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+|\n+", cleaned)
    claims: list[str] = []
    for part in raw_parts:
        s = re.sub(r"^[-*#\d.)\s]+", "", part).replace("**", "").strip()
        if len(s) < 12:
            continue
        if s.lower().startswith(("insufficient database records", "sources:", "note:")):
            continue
        claims.append(s)
    if not claims and len(cleaned) >= 5:
        claims.append(cleaned)
    return claims[:12]


def _extract_categories(text: str) -> set[str]:
    tl = text.lower()
    found: set[str] = set()
    for cat in _NOBEL_CATEGORIES:
        if cat.lower() in tl:
            found.add(cat)
    if "medicine" in tl and "Physiology or Medicine" not in found:
        found.add("Physiology or Medicine")
    if "economic" in tl and "Economic Sciences" not in found:
        found.add("Economic Sciences")
    return found


def _extract_years(text: str) -> set[str]:
    return set(re.findall(r"\b(19\d{2}|20\d{2})\b", text))


_NON_ENTITY_PHRASES = {
    "nobel prize",
    "economic sciences",
    "physiology medicine",
    "royal swedish",
    "swedish academy",
    "norwegian nobel",
    "karolinska institutet",
}


def _extract_person_entities(claim: str) -> list[tuple[str, str]]:
    """Extract (first, last) lowercase name pairs from capitalized person names in claim."""
    raw = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)\b", claim)
    pairs: list[tuple[str, str]] = []
    for candidate in raw:
        parts = [re.sub(r"[^a-z]", "", p.lower()) for p in candidate.split()]
        parts = [p for p in parts if len(p) >= 2]
        if len(parts) < 2:
            continue
        first_last = f"{parts[0]} {parts[-1]}"
        if first_last in _NON_ENTITY_PHRASES:
            continue
        pairs.append((parts[0], parts[-1]))
    return pairs


def _lexical_nli_score(claim: str, chunk: RetrievedChunk) -> tuple[float, float, float, str]:
    """Deterministic NLI heuristic detecting token entailment, year mismatch, and category mismatch."""
    c_blob = f"{chunk.title} {chunk.content}".lower()
    claim_lower = claim.lower()

    claim_tokens = set(tokenize(claim))
    chunk_tokens = set(tokenize(c_blob))
    if not claim_tokens:
        return 0.0, 0.0, 1.0, "empty claim"

    # Focus on content overlap ratio
    overlap = len(claim_tokens & chunk_tokens) / max(1, len(claim_tokens))

    # Check if named person entities in the claim appear (supporting middle initials like "John J. Hopfield")
    entity_pairs = _extract_person_entities(claim)
    entity_present = (
        any(first in chunk_tokens and last in chunk_tokens for first, last in entity_pairs)
        if entity_pairs
        else False
    )

    # Contradiction signal 1: Claim asserts a Nobel category, chunk mentions the same entity/year with a different category
    claim_cats = _extract_categories(claim)
    chunk_cats = _extract_categories(chunk.title + " " + chunk.content)
    if claim_cats and chunk_cats and entity_present and not (claim_cats & chunk_cats):
        return (
            0.08,
            0.86,
            0.06,
            f"Category mismatch: claim cites {sorted(claim_cats)} while record cites {sorted(chunk_cats)}",
        )

    # Contradiction signal 2: Same entity + same category, different award year
    claim_years = _extract_years(claim)
    chunk_years = _extract_years(chunk.title + " " + chunk.content)
    if claim_years and chunk_years and entity_present and (claim_cats & chunk_cats or not claim_cats):
        if not (claim_years & chunk_years):
            return (
                0.12,
                0.78,
                0.10,
                f"Year mismatch: claim cites {sorted(claim_years)} while record cites {sorted(chunk_years)}",
            )

    # Contradiction signal 3: Explicit negation mismatch ("did not win" vs "won" / "awarded")
    claim_neg = bool(re.search(r"\b(never|did not|didn't|not awarded|failed to win)\b", claim_lower))
    chunk_pos = bool(re.search(r"\b(won|awarded|received|prize|laureate)\b", c_blob))
    if claim_neg and chunk_pos and (entity_present or overlap >= 0.45):
        return 0.10, 0.80, 0.10, "Negation contradicts affirmative database award record."

    # Numeric count check for SQL rows (normalize comma-formatted numbers like 514,230 -> 514230)
    norm_claim = re.sub(r"(?<=\d),(?=\d{3}\b)", "", claim)
    norm_blob = re.sub(r"(?<=\d),(?=\d{3}\b)", "", c_blob)
    claim_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_claim)) - claim_years
    if chunk.source_type == "sql_row" and claim_nums:
        chunk_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_blob))
        exact_or_approx = bool(claim_nums & chunk_nums)
        if not exact_or_approx:
            try:
                c_vals = [float(x) for x in claim_nums]
                b_vals = [float(x) for x in chunk_nums]
                exact_or_approx = any(
                    abs(cv - bv) <= max(0.05, 0.001 * abs(bv)) for cv in c_vals for bv in b_vals
                )
            except ValueError:
                pass
        if exact_or_approx:
            ent = min(0.95, 0.72 + 0.23 * overlap)
            return round(ent, 4), 0.02, round(1.0 - ent - 0.02, 4), "Matches SQL aggregate/row value."
        if overlap >= 0.4:
            return 0.15, 0.74, 0.11, f"Numeric mismatch against SQL row ({sorted(claim_nums)})."

    entail = min(0.96, overlap * 1.15)
    # A chunk that never mentions the named person in the claim cannot entail a claim about them.
    if entity_pairs and not entity_present:
        entail = min(entail, 0.42)
    neutral = max(0.0, 1.0 - entail)
    return round(entail, 4), 0.02, round(neutral, 4), "Lexical/entity overlap check."


class NLIAuditor:
    """Verifies extracted factual claims against retrieved DB records."""

    def __init__(self, settings: Settings, llm_client: OpenAICompatibleLLMClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self._cross_encoder: Any = None
        self.backend_name = "hybrid-lexical-llm-nli"
        if settings.ml_models_enabled:
            self._load_nli_model()

    def _load_nli_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.settings.nli_model)
            self.backend_name = f"nli-cross-encoder:{self.settings.nli_model}"
            logger.info("nli_model_loaded", model=self.settings.nli_model)
        except Exception as exc:
            logger.warning("nli_model_load_failed_fallback", error=str(exc))
            self._cross_encoder = None

    def _softmax(self, logits: list[float]) -> list[float]:
        import math

        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps) or 1.0
        return [e / s for e in exps]

    def _llm_verify_claim(self, claim: str, evidence: list[RetrievedChunk]) -> ClaimAudit | None:
        if not evidence:
            return None
        char_budget = self.llm_client.evidence_char_budget
        context_block = "\n\n".join(
            f"[{c.chunk_id}] {c.title}: {c.content[:char_budget]}" for c in evidence[:5]
        )
        system_prompt = (
            "You are a strict Natural Language Inference (NLI) fact auditor. "
            "Judge whether the CLAIM is entailed, contradicted, or unsupported by the EVIDENCE rows alone. "
            "Respond with strict JSON only: "
            '{"verdict":"entailed|contradicted|unsupported","entailment":0.0,"contradiction":0.0,'
            '"neutral":0.0,"supporting_chunk_ids":[],"note":"brief reason"}'
        )
        user_prompt = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{context_block}"
        res = self.llm_client.chat(system_prompt, user_prompt, temperature=0.0, task="nli")
        if not res or not res.text:
            return None
        parsed = extract_json_object(res.text)
        if not parsed:
            return None
        verdict = str(parsed.get("verdict", "unsupported")).lower()
        if verdict not in ("entailed", "contradicted", "unsupported"):
            verdict = "unsupported"
        return ClaimAudit(
            claim=claim,
            verdict=verdict,  # type: ignore[arg-type]
            entailment_score=round(float(parsed.get("entailment") or 0.0), 4),
            contradiction_score=round(float(parsed.get("contradiction") or 0.0), 4),
            neutral_score=round(float(parsed.get("neutral") or 0.0), 4),
            supporting_chunk_ids=[str(x) for x in (parsed.get("supporting_chunk_ids") or [])],
            method=f"llm-nli:{res.model}",
            note=str(parsed.get("note") or ""),
        )

    def _verify_single_claim(
        self,
        claim: str,
        evidence: list[RetrievedChunk],
        use_llm_judge: bool = True,
    ) -> ClaimAudit:
        if not evidence:
            return ClaimAudit(
                claim=claim,
                verdict="unsupported",
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                supporting_chunk_ids=[],
                method="empty-evidence-gate",
                note="No database records were retrieved to verify this claim.",
            )

        # Path 1: Local NLI Cross-Encoder (DeBERTa-v3-small)
        if self._cross_encoder is not None:
            try:
                pairs = [(f"{c.title}. {c.content[:900]}", claim) for c in evidence[:6]]
                raw_logits = self._cross_encoder.predict(pairs)
                best_ent, best_con, best_neu = 0.0, 0.0, 1.0
                ent_ids: list[str] = []
                con_ids: list[str] = []
                for chunk, row in zip(evidence[:6], raw_logits, strict=False):
                    probs = self._softmax([float(x) for x in row])
                    # Standard DeBERTa MNLI order: [contradiction, entailment, neutral]
                    p_con, p_ent, p_neu = probs[0], probs[1], probs[2]
                    if p_ent > best_ent:
                        best_ent, best_neu = p_ent, p_neu
                    if p_con > best_con:
                        best_con = p_con
                    if p_ent >= self.settings.entailment_threshold:
                        ent_ids.append(chunk.chunk_id)
                    if p_con >= self.settings.contradiction_threshold:
                        con_ids.append(chunk.chunk_id)

                if best_con >= self.settings.contradiction_threshold and best_con > best_ent:
                    return ClaimAudit(
                        claim=claim,
                        verdict="contradicted",
                        entailment_score=round(best_ent, 4),
                        contradiction_score=round(best_con, 4),
                        neutral_score=round(best_neu, 4),
                        supporting_chunk_ids=con_ids,
                        method=self.backend_name,
                        note="NLI cross-encoder detected contradiction against source record.",
                    )
                if best_ent >= self.settings.entailment_threshold:
                    return ClaimAudit(
                        claim=claim,
                        verdict="entailed",
                        entailment_score=round(best_ent, 4),
                        contradiction_score=round(best_con, 4),
                        neutral_score=round(best_neu, 4),
                        supporting_chunk_ids=ent_ids,
                        method=self.backend_name,
                        note="Entailed by retrieved database evidence.",
                    )
                return ClaimAudit(
                    claim=claim,
                    verdict="unsupported",
                    entailment_score=round(best_ent, 4),
                    contradiction_score=round(best_con, 4),
                    neutral_score=round(best_neu, 4),
                    supporting_chunk_ids=[],
                    method=self.backend_name,
                    note="Below entailment threshold.",
                )
            except Exception as exc:
                logger.warning("nli_predict_failed_fallback", error=str(exc))

        # Path 2: Deterministic lexical/entity/category/year contradiction checker
        best_ent, best_con, best_neu = 0.0, 0.0, 1.0
        best_note = ""
        support_ids: list[str] = []
        con_ids = []
        for chunk in evidence[:6]:
            ent, con, neu, note = _lexical_nli_score(claim, chunk)
            if con >= self.settings.contradiction_threshold and con > best_con:
                best_con = con
                best_note = note
                con_ids.append(chunk.chunk_id)
            if ent > best_ent:
                best_ent, best_neu = ent, neu
                if not con_ids:
                    best_note = note
            if ent >= self.settings.entailment_threshold:
                support_ids.append(chunk.chunk_id)

        if best_con >= self.settings.contradiction_threshold:
            return ClaimAudit(
                claim=claim,
                verdict="contradicted",
                entailment_score=round(best_ent, 4),
                contradiction_score=round(best_con, 4),
                neutral_score=round(best_neu, 4),
                supporting_chunk_ids=con_ids,
                method="deterministic-nli-guard",
                note=best_note,
            )

        if best_ent >= self.settings.entailment_threshold:
            return ClaimAudit(
                claim=claim,
                verdict="entailed",
                entailment_score=round(best_ent, 4),
                contradiction_score=round(best_con, 4),
                neutral_score=round(best_neu, 4),
                supporting_chunk_ids=support_ids,
                method="deterministic-nli-guard",
                note=best_note,
            )

        # Path 3: Optional LLM judge for semantic paraphrases the lexical check missed
        if use_llm_judge:
            llm_verdict = self._llm_verify_claim(claim, evidence)
            if llm_verdict is not None:
                return llm_verdict

        return ClaimAudit(
            claim=claim,
            verdict="unsupported",
            entailment_score=round(best_ent, 4),
            contradiction_score=round(best_con, 4),
            neutral_score=round(best_neu, 4),
            supporting_chunk_ids=[],
            method="deterministic-nli-guard",
            note=best_note or "Claim did not meet entailment threshold against retrieved records.",
        )

    def audit(
        self,
        draft_answer: str,
        evidence: list[RetrievedChunk],
        query: str = "",
        strict_mode: bool = True,
        use_llm_judge: bool = True,
    ) -> AuditReport:
        if not evidence:
            return AuditReport(
                draft_answer=draft_answer,
                final_answer=INSUFFICIENT_RECORDS_MESSAGE,
                overall_status="insufficient_records",
                grounding_score=0.0,
                entailed_count=0,
                contradicted_count=0,
                unsupported_count=0,
                claims=[],
                failure_reasons=["No supporting database records matched the query."],
                suggested_rewrite_hint="broaden keywords, add explicit year range, or map category synonyms",
            )

        claims = extract_claims(draft_answer)
        if not claims:
            return AuditReport(
                draft_answer=draft_answer,
                final_answer=INSUFFICIENT_RECORDS_MESSAGE,
                overall_status="insufficient_records",
                grounding_score=0.0,
                entailed_count=0,
                contradicted_count=0,
                unsupported_count=0,
                claims=[],
                failure_reasons=["Draft response contained no verifiable factual claims."],
                suggested_rewrite_hint="clarify specific entity, category, or year range",
            )

        audited = [
            self._verify_single_claim(c, evidence, use_llm_judge=use_llm_judge) for c in claims
        ]
        entailed = [a for a in audited if a.verdict == "entailed"]
        contradicted = [a for a in audited if a.verdict == "contradicted"]
        unsupported = [a for a in audited if a.verdict == "unsupported"]

        total = len(audited)
        score = round(len(entailed) / total, 4) if total else 0.0
        reasons: list[str] = []
        if contradicted:
            reasons.append(f"{len(contradicted)} claim(s) contradicted database records.")
        if unsupported:
            reasons.append(f"{len(unsupported)} claim(s) lacked sufficient entailment support.")

        # Diagnose missing date range / rewrite hint for System 2 retry loop.
        rewrite_hint: str | None = None
        if contradicted or unsupported:
            has_year = bool(re.search(r"\b(19\d{2}|20\d{2})\b", query))
            if not has_year and re.search(r"\b(recent|latest|new|this year|last year)\b", query.lower()):
                rewrite_hint = "missing explicit year range (e.g., 2024 2025)"
            elif contradicted:
                rewrite_hint = "category or year mismatch detected against retrieved record"
            else:
                rewrite_hint = "insufficient entity specificity; expand with synonyms and official category names"

        if not contradicted and not unsupported:
            status = "grounded"
            final_answer = draft_answer
        elif entailed:
            status = "partially_grounded"
            final_answer = (
                " ".join(a.claim for a in entailed)
                if strict_mode
                else draft_answer
            )
        else:
            status = "rejected"
            final_answer = INSUFFICIENT_RECORDS_MESSAGE if strict_mode else draft_answer

        return AuditReport(
            draft_answer=draft_answer,
            final_answer=final_answer,
            overall_status=status,  # type: ignore[arg-type]
            grounding_score=score,
            entailed_count=len(entailed),
            contradicted_count=len(contradicted),
            unsupported_count=len(unsupported),
            claims=audited,
            failure_reasons=reasons,
            suggested_rewrite_hint=rewrite_hint,
        )
