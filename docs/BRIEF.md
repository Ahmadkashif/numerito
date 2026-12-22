# Customer brief: P5 Sequence Probability (Numerito)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Fits the spec

**Customer:** Spanish-language tax prep firms filing 50-200+ ITIN (W-7) applications a season

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Clients call us over and over about their ITIN, and the IRS line is the only way to check it."

**Evidence:** Unsourced (model-written) · fit inferred. Research vault entry `niches/tax-prep-firms/spanish-language-tax-prep/fix.md`.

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

## Limits and guardrails

- FSDD is English, but these callers speak Spanish. Spanish digits need recorded or TTS audio (check Kokoro's Spanish voices), flagged as synthetic.
- The agent can't check IRS status; it answers from the firm's own records.
- The 2-3 hours a week of status calls is unsourced. Use fake numbers only, because ITINs are real tax IDs.
