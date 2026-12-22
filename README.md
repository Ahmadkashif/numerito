# Numerito

Reads an application number off a phone call and answers the status question from the firm's own records.

P5 of the voice AI study track: **Sequence Probability**. Private repo.

**Customer:** Spanish-language tax prep firms filing 50-200+ ITIN (W-7) applications a season.

**Their pain:** "Clients call us over and over about their ITIN, and the IRS line is the only way to check it."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p05_seqprob demo
./vl -m pytest p05_seqprob -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p05.html`
- `CLAUDE.md`: the rules the building agent follows.
