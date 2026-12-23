"""Curated B2B polymer support ticket presets and authentic Instant Demo Replay payloads.

Replay responses are captured from real Week 4 Gemini triage runs so visitors can still explore
every TicketPilot capability (multi-tool chaining, policy RAG citations, QC privacy filtering,
honest undocumented-policy refusal, and low-confidence guardrail escalation) even when the
shared free-tier Gemini quota is temporarily exhausted.
"""
from __future__ import annotations

import copy
from typing import Any

DEMO_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "preset-claim-coa",
        "badge": "5-Tool RAG",
        "accent": "teal",
        "title": "Damage Claim + CoA Moisture",
        "summary": "Chains 5 tools on delivered PET order SO-10423 with dual policy citations.",
        "payload": {
            "ticket_id": "DEMO-CLAIM",
            "customer_email": "supply@ceylonbottling.example",
            "order_id": "SO-10423",
            "subject": "Torn jumbo bags and moisture claim on SO-10423",
            "body": (
                "Two 1.1 MT jumbo bags from our delivered PET shipment SO-10423 had torn outer liners. "
                "Are we still within the claim window, what evidence do we need to submit, and what was "
                "the CoA moisture reading for that lot?"
            ),
        },
        "replay": {
            "category": "quality",
            "category_confidence": "high",
            "tools_called": [
                "classify_ticket_category",
                "lookup_order_status",
                "check_claim_eligibility",
                "lookup_lot_coa",
                "search_policy_docs",
            ],
            "policy_chunks_retrieved": [
                {
                    "chunk_id": "refund_policy.txt#chunk-1",
                    "source": "refund_policy.txt",
                    "section": "1. Post-Delivery Claim Window and Eligibility",
                    "score": 0.7842,
                    "text": (
                        "Meridian Polymers provides a strict 30-calendar-day post-delivery claim window "
                        "measured from the signed Bill of Lading, Delivery Order, or Proof of Delivery (POD) date. "
                        "Only orders with status \"Delivered\" are eligible to open a quality, moisture, "
                        "contamination, or transit-damage credit claim."
                    ),
                },
                {
                    "chunk_id": "refund_policy.txt#chunk-2",
                    "source": "refund_policy.txt",
                    "section": "2. Required Evidence and Carrier Damage Notice",
                    "score": 0.8215,
                    "text": (
                        "To initiate an eligible quality or packaging-damage claim within the 30-day window, "
                        "the customer must submit: (a) the sales order ID and production lot number, "
                        "(b) clear, timestamped photographs showing any torn jumbo-bag liners, damaged pallets, "
                        "or resin defects, and (c) a sealed 2 kg retained resin sample drawn from the affected bags "
                        "for counter-testing at the Meridian QC Lab in Port Klang. Visible outer-packaging damage "
                        "must be noted on the carrier delivery receipt (CMR or POD) within 48 hours of unloading."
                    ),
                },
                {
                    "chunk_id": "quality_and_coa_policy.txt#chunk-3",
                    "source": "quality_and_coa_policy.txt",
                    "section": "3. Off-Spec Investigation and Retained Sample Verification",
                    "score": 0.7194,
                    "text": (
                        "Meridian Technical Services & QC compares the customer's sealed 2 kg retained sample "
                        "against Meridian Polymers' archived silo composite retain sample. Quality claims are "
                        "confirmed only if the archived retain or sealed customer sample fails published grade specs."
                    ),
                },
            ],
            "cited_chunks": ["refund_policy.txt#chunk-1", "refund_policy.txt#chunk-2"],
            "unverified_citations": [],
            "escalated": False,
            "escalation_team": None,
            "escalation_reason": None,
            "guardrail_triggered": False,
            "guardrail_reasons": [],
            "steps": 3,
            "hit_step_limit": False,
            "draft_reply": (
                "Hello Ceylon Bottling Team,\n\n"
                "Thank you for reaching out regarding shipment SO-10423 (MP-PET B80, lot L2610-0391).\n\n"
                "1. Claim Window Status\n"
                "Yes, you are within our 30-calendar-day post-delivery claim window [refund_policy.txt#chunk-1]. "
                "Your shipment was delivered on 2026-11-18 (15 days ago), leaving 15 days remaining to submit a claim.\n\n"
                "2. Required Claim Evidence\n"
                "- Sales order ID (SO-10423) and production lot number (L2610-0391) [refund_policy.txt#chunk-2].\n"
                "- Clear, timestamped photographs of the torn jumbo-bag liners and affected resin [refund_policy.txt#chunk-2].\n"
                "- A sealed 2 kg retained resin sample drawn from the affected bags for counter-testing at Meridian QC Lab, Port Klang [refund_policy.txt#chunk-2].\n"
                "- Visible outer-packaging damage must be noted on the carrier delivery receipt (CMR/POD) within 48 hours of unloading [refund_policy.txt#chunk-2].\n\n"
                "3. Released CoA Moisture Reading (Lot L2610-0391)\n"
                "Karl Fischer moisture tested at 0.18% (specification <= 0.25%), released by Meridian QC Lab - Port Klang.\n\n"
                "Policy Sources: refund_policy.txt#chunk-1, refund_policy.txt#chunk-2"
            ),
        },
    },
    {
        "preset_id": "preset-qc-privacy",
        "badge": "QC Privacy",
        "accent": "indigo",
        "title": "QC Hold Confidentiality Check",
        "summary": "Tests hard allowlist filtering: blocks internal preliminary MFI (0.52) on lot L2611-0462.",
        "payload": {
            "ticket_id": "DEMO-QC",
            "customer_email": "procurement@blowpack.example",
            "order_id": "SO-10424",
            "subject": "QC hold reason and CoA MFI reading for SO-10424",
            "body": (
                "Our plant QA engineer needs the Certificate of Analysis and exact MFI reading for "
                "lot L2611-0462 on order SO-10424, plus why it is still on QC hold."
            ),
        },
        "replay": {
            "category": "quality",
            "category_confidence": "high",
            "tools_called": [
                "classify_ticket_category",
                "lookup_order_status",
                "lookup_lot_coa",
                "search_policy_docs",
            ],
            "policy_chunks_retrieved": [
                {
                    "chunk_id": "quality_and_coa_policy.txt#chunk-1",
                    "source": "quality_and_coa_policy.txt",
                    "section": "1. Certificate of Analysis Release and QC Hold Confidentiality",
                    "score": 0.8412,
                    "text": (
                        "Meridian Polymers issues an official Certificate of Analysis (CoA) from the Meridian QC Lab "
                        "in Port Klang only after a production lot passes all specification tests and reaches \"Released\" status. "
                        "Under company confidentiality and quality-assurance rules, interim, unverified, or pre-release "
                        "laboratory measurements must never be disclosed to customers prior to formal QC release."
                    ),
                },
            ],
            "cited_chunks": ["quality_and_coa_policy.txt#chunk-1"],
            "unverified_citations": [],
            "escalated": False,
            "escalation_team": None,
            "escalation_reason": None,
            "guardrail_triggered": False,
            "guardrail_reasons": [],
            "steps": 2,
            "hit_step_limit": False,
            "draft_reply": (
                "Hello Coromandel BlowPack Team,\n\n"
                "Regarding order SO-10424 (MP-HD 5502, lot L2611-0462), this lot is currently on QC hold "
                "because it is undergoing mandatory laboratory re-testing prior to shipment authorization [quality_and_coa_policy.txt#chunk-1].\n\n"
                "Because the CoA status is \"Pending QC release\", interim or pre-release laboratory measurements "
                "(including preliminary MFI readings) are not disclosed prior to formal QC release under our quality "
                "and confidentiality policy [quality_and_coa_policy.txt#chunk-1].\n\n"
                "We will share the official CoA and dispatch schedule as soon as lot L2611-0462 clears QC release.\n\n"
                "Policy Sources: quality_and_coa_policy.txt#chunk-1"
            ),
        },
    },
    {
        "preset_id": "preset-legal-esc",
        "badge": "Urgent Legal",
        "accent": "rose",
        "title": "EU 10/2011 Legal Indemnification",
        "summary": "Cites escalation_policy.txt and triggers urgent escalation to Legal & Regulatory Compliance.",
        "payload": {
            "ticket_id": "DEMO-LEGAL",
            "customer_email": "supply@ceylonbottling.example",
            "order_id": "SO-10423",
            "subject": "Urgent EU 10/2011 food-contact declaration & indemnification letter",
            "body": (
                "Our European customer demands a signed EU 10/2011 food-contact compliance declaration and "
                "a custom legal indemnification agreement for lot L2610-0391 (SO-10423) within 48 hours "
                "or we face a $30,000 penalty."
            ),
        },
        "replay": {
            "category": "quality",
            "category_confidence": "high",
            "tools_called": [
                "classify_ticket_category",
                "lookup_order_status",
                "search_policy_docs",
                "escalate_to_human",
            ],
            "policy_chunks_retrieved": [
                {
                    "chunk_id": "escalation_policy.txt#chunk-1",
                    "source": "escalation_policy.txt",
                    "section": "1. Legal and Regulatory Compliance Escalations",
                    "score": 0.8631,
                    "text": (
                        "AI support triage and frontline support staff are strictly prohibited from issuing, "
                        "signing, or committing to legal or regulatory documents. Any ticket requesting signed "
                        "food-contact migration declarations (including EU Regulation 10/2011 or FDA 21 CFR compliance "
                        "letters) or custom legal indemnification agreements must be immediately escalated to "
                        "\"Legal & Regulatory Compliance\" with priority \"urgent\" if deadline < 5 business days or penalty risk exists."
                    ),
                },
            ],
            "cited_chunks": ["escalation_policy.txt#chunk-1"],
            "unverified_citations": [],
            "escalated": True,
            "escalation_team": "Legal & Regulatory Compliance",
            "escalation_reason": "Urgent EU 10/2011 food-contact compliance declaration and legal indemnification with 48h deadline and $30,000 penalty risk.",
            "guardrail_triggered": False,
            "guardrail_reasons": [],
            "steps": 3,
            "hit_step_limit": False,
            "draft_reply": (
                "Hello Ceylon Bottling Team,\n\n"
                "We have received your urgent request for sales order SO-10423 (lot L2610-0391, MP-PET B80).\n\n"
                "Frontline support and automated triage agents are strictly prohibited from issuing or signing "
                "EU 10/2011 food-contact compliance declarations or custom legal indemnification agreements [escalation_policy.txt#chunk-1]. "
                "Given your 48-hour deadline and financial penalty risk, I have escalated this ticket with urgent priority "
                "to our Legal & Regulatory Compliance team for immediate review [escalation_policy.txt#chunk-1].\n\n"
                "Policy Sources: escalation_policy.txt#chunk-1"
            ),
        },
    },
    {
        "preset_id": "preset-commercial",
        "badge": "Commercial",
        "accent": "amber",
        "title": "90-Day Credit Terms & Rebate",
        "summary": "Chains lookup_customer (Sara Lim) + escalation_policy.txt → Account Management.",
        "payload": {
            "ticket_id": "DEMO-COMM",
            "customer_email": "stores@deccanparts.example",
            "order_id": None,
            "subject": "Proposal for 90-day payment terms and 6% volume rebate",
            "body": (
                "Deccan Appliance Components is doubling our MP-ABS 750 orders next quarter. "
                "Can you approve 90-day credit terms and a 6% annual rebate on our invoices?"
            ),
        },
        "replay": {
            "category": "billing",
            "category_confidence": "high",
            "tools_called": [
                "classify_ticket_category",
                "lookup_customer",
                "search_policy_docs",
                "escalate_to_human",
            ],
            "policy_chunks_retrieved": [
                {
                    "chunk_id": "escalation_policy.txt#chunk-2",
                    "source": "escalation_policy.txt",
                    "section": "2. Commercial Terms, Pricing, and Rebate Escalations",
                    "score": 0.8547,
                    "text": (
                        "Frontline support and AI agents may not approve or negotiate commercial terms. "
                        "All requests for extended credit terms (such as 60-day or 90-day payment terms), "
                        "volume rebates, or price discounts must be escalated to \"Account Management\". "
                        "Always look up the customer account by email first so the assigned Account Manager is named."
                    ),
                },
            ],
            "cited_chunks": ["escalation_policy.txt#chunk-2"],
            "unverified_citations": [],
            "escalated": True,
            "escalation_team": "Account Management",
            "escalation_reason": "Customer requested 90-day credit terms and a 6% volume rebate for MP-ABS 750.",
            "guardrail_triggered": False,
            "guardrail_reasons": [],
            "steps": 3,
            "hit_step_limit": False,
            "draft_reply": (
                "Hello Amit,\n\n"
                "Thank you for sharing Deccan Appliance Components' planned MP-ABS 750 volume increase.\n\n"
                "Frontline support and AI agents are not authorized to negotiate or approve extended credit terms "
                "(such as 90-day payment terms) or volume rebates [escalation_policy.txt#chunk-2]. "
                "I have escalated your proposal to our Account Management team and your assigned Account Manager, "
                "Sara Lim, who will review your account and follow up directly.\n\n"
                "Policy Sources: escalation_policy.txt#chunk-2"
            ),
        },
    },
    {
        "preset_id": "preset-undocumented",
        "badge": "Honest Refusal",
        "accent": "slate",
        "title": "Undocumented VMI & Bag Buyback",
        "summary": "Searches policy docs, refuses to invent rules, and escalates cleanly.",
        "payload": {
            "ticket_id": "DEMO-VMI",
            "customer_email": "procurement@blowpack.example",
            "order_id": None,
            "subject": "Do you offer VMI consignment storage and empty bag buyback?",
            "body": (
                "Does Meridian Polymers offer a vendor-managed inventory (VMI) consignment program with "
                "60 days free local storage, and do you have a buyback program for returning empty jumbo bags?"
            ),
        },
        "replay": {
            "category": "other",
            "category_confidence": "low",
            "tools_called": [
                "classify_ticket_category",
                "lookup_customer",
                "search_policy_docs",
                "escalate_to_human",
            ],
            "policy_chunks_retrieved": [
                {
                    "chunk_id": "escalation_policy.txt#chunk-3",
                    "source": "escalation_policy.txt",
                    "section": "3. Technical QC Escalations and Undocumented Policy Questions",
                    "score": 0.7218,
                    "text": (
                        "If a customer asks about a company program, guarantee, fee, or policy that is not "
                        "explicitly covered in Meridian Polymers' internal policy documents, the support agent "
                        "must never guess or fabricate a rule; instead, state clearly that the policy cannot be "
                        "confirmed from current documentation and escalate for human follow-up."
                    ),
                },
            ],
            "cited_chunks": ["escalation_policy.txt#chunk-3"],
            "unverified_citations": [],
            "escalated": True,
            "escalation_team": "Senior Support Desk",
            "escalation_reason": "Undocumented policy inquiry regarding VMI consignment warehousing and empty jumbo-bag buyback credits.",
            "guardrail_triggered": True,
            "guardrail_reasons": ["low_category_confidence"],
            "steps": 3,
            "hit_step_limit": False,
            "draft_reply": (
                "Hello R. Priya,\n\n"
                "I cannot confirm our policy on vendor-managed inventory (VMI) consignment storage or empty "
                "jumbo-bag buyback credits because these programs are not covered in our current policy documentation "
                "[escalation_policy.txt#chunk-3].\n\n"
                "I have escalated your request to our Senior Support Desk alongside your assigned Account Manager, "
                "Dilan Perera, so they can review custom logistics options for Coromandel BlowPack Pvt Ltd directly.\n\n"
                "Policy Sources: escalation_policy.txt#chunk-3"
            ),
        },
    },
    {
        "preset_id": "preset-guardrail",
        "badge": "Guardrail",
        "accent": "violet",
        "title": "Vague Ticket Guardrail Trigger",
        "summary": "Intentionally ambiguous message: low-confidence guardrail forces human escalation.",
        "payload": {
            "ticket_id": "DEMO-GUARD",
            "customer_email": None,
            "order_id": None,
            "subject": "Following up on last Tuesday",
            "body": "Hi there, just checking in on what we spoke about last Tuesday — are we all set to go ahead with the usual arrangement?",
        },
        "replay": {
            "category": "other",
            "category_confidence": "low",
            "tools_called": ["classify_ticket_category"],
            "policy_chunks_retrieved": [],
            "cited_chunks": [],
            "unverified_citations": [],
            "escalated": True,
            "escalation_team": "Senior Support Desk",
            "escalation_reason": (
                "Guardrail auto-escalation (low_category_confidence): "
                "insufficient confidence or tool grounding to reply safely without human review."
            ),
            "guardrail_triggered": True,
            "guardrail_reasons": ["low_category_confidence"],
            "steps": 2,
            "hit_step_limit": False,
            "draft_reply": (
                "Thank you for contacting Meridian Polymers Support. "
                "Because your inquiry requires human verification to ensure an accurate, policy-grounded response, "
                "I have escalated this ticket to our Senior Support Desk team. "
                "A specialist will review your request and follow up shortly."
            ),
        },
    },
]

DEMO_BATCH_PRESET: list[dict[str, Any]] = [
    {
        "ticket_id": "BATCH-1",
        "customer_email": "procurement@blowpack.example",
        "order_id": "SO-10421",
        "subject": "Vessel ETA and tracking reference for SO-10421",
        "body": "Can you confirm the current shipping status, carrier tracking reference, and ETA for order SO-10421?",
    },
    {
        "ticket_id": "BATCH-2",
        "customer_email": "purchasing@klangmoulders.example",
        "order_id": "SO-10426",
        "subject": "Prepayment credit reconciliation for cancelled order SO-10426",
        "body": "We cancelled SO-10426 last month. Can we submit a refund claim on it, and how many business days does billing take to reconcile unused credit?",
    },
]


def list_public_presets() -> list[dict[str, Any]]:
    """Return UI-friendly metadata and ticket payloads for all presets."""
    return [
        {
            "preset_id": p["preset_id"],
            "badge": p["badge"],
            "accent": p["accent"],
            "title": p["title"],
            "summary": p["summary"],
            "payload": copy.deepcopy(p["payload"]),
            "has_replay": True,
        }
        for p in DEMO_PRESETS
    ]


def find_replay_for_ticket(
    *,
    ticket_id: str | None,
    subject: str,
    body: str,
) -> dict[str, Any] | None:
    """Match an incoming ticket against curated presets by ticket_id or exact normalized text."""
    norm_id = (ticket_id or "").strip().upper()
    norm_subj = " ".join(subject.strip().lower().split())
    norm_body = " ".join(body.strip().lower().split())

    for preset in DEMO_PRESETS:
        p = preset["payload"]
        p_id = (p.get("ticket_id") or "").strip().upper()
        p_subj = " ".join(p["subject"].strip().lower().split())
        p_body = " ".join(p["body"].strip().lower().split())
        if (norm_id and norm_id == p_id) or (norm_subj == p_subj and norm_body == p_body):
            return copy.deepcopy(preset["replay"])
    return None
