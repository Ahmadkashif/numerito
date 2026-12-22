# Customer brief: P5 Sequence Probability (Numerito)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Fits the spec

**Customer:** Spanish-language tax prep firms filing 50-200+ ITIN (W-7) applications a season

**Their pain:** "Clients call us over and over about their ITIN, and the IRS line is the only way to check it."

**Evidence:** Unsourced (model-written) · fit inferred. Vault entry `niches/tax-prep-firms/spanish-language-tax-prep/fix.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

## What changes in the build

- The capstone phone-line digit reader takes a fake 9-digit application number over Twilio-format μ-law frames.
- It looks the number up in a mock SQLite tracker of the firm's own W-7 cases, for example "sent to the IRS on 3 Feb, no letter yet".
- The n-gram LM learns the number format as a prior.

## The demo you show

Stream a caller saying the number, then print the decoded digits, the latency of each stage and the tracker's answer.

## The number that answers the pain

Digit error rate and whole-number exact match (all 9 digits right) on held-out speakers.

## Interview line

> For an ID number, one wrong digit means the wrong record, so I report exact match on the whole string, not just digit error.

## Before saying it in public

- FSDD is English, but these callers speak Spanish. Spanish digits need recorded or TTS audio (check Kokoro's Spanish voices), flagged as synthetic.
- The agent can't check IRS status; it answers from the firm's own records.
- The 2-3 hours a week of status calls is unsourced. Use fake numbers only, because ITINs are real tax IDs.
