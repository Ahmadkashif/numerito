# Numerito

Reads an application number off a phone call and answers the status question from the firm's own records.

P5 of a 20-build voice AI portfolio: **Sequence Probability**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Spanish-language tax prep firms filing 50-200+ ITIN (W-7) applications a season.

**The problem, in their words** (paraphrased from research notes): "Clients call us over and over about their ITIN, and the IRS line is the only way to check it."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p05_seqprob demo
./vl -m pytest p05_seqprob -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p05.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
