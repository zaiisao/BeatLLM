# Context length causal audit protocol

The frozen machine readable protocol is [protocol.json](protocol.json). The base is the verified overnight research commit. All fresh inference uses frozen O2-250, Qwen and Explore This. The primary panel has the same 59 development recordings. No confirmation, independent test or GTZAN data are used.

## Contrasts

- A0 is the ordinary five second question and target. A1 shifts all rotary positions. A2 prepends masked slots while preserving visible rotary positions. A3 shifts the visible positions with those slots. A4 inserts a rotary gap between music and question without adding tokens. Offsets use the actual projected token counts for 10, 20 and 30 seconds.
- B6 contains only the fixed target with an interval question. B4 adds correctly ordered surrounding blocks from the same recording. B3 substitutes naturally projected blocks from other recordings with identical auxiliary counts, using the nearest projected norm. B0 masks extra slots, B1 zeros their music vectors, B2 permutes their music vectors, and B5 repeats target music on destination slots. B1, B2 and B5 are artificial controls. All B variants use crop relative global timestamp anchors. B3 and B4 preserve target, question and total token positions. Donor assignments are recorded in donors.json.
- D0 adapts each five second block independently. D1 adapts all 30 seconds and slices the target. D2 blocks cross block attention with local time features. D3 also preserves global time features. D4 gives the adapter one second of context on either side where available. The target is rebased for Qwen in D conditions. The exact historical ordinary five second question is used.
- C0 is the unforced B4 generation. C1 replays its completed prefix, C2 supplies correct preceding events, C3 displaces one event, C4 removes an ordinary beat, C5 flips an event type, C6 inserts an event, C7 uses a regular uninformative prefix and C8 uses the local D0 generation. Cuts at 1, 2.5 and 4 seconds do not depend on annotations. Only the newly generated suffix is scored. The six recording audio control replaces music vectors with zeros or matched donor vectors while retaining anchors and the prefix.
- The bounded factorial crosses target adapter context, short or extended visible Qwen input, and natural or correct history at 2.5 seconds. All cells use the same interval question. Extended context blocks are held fixed across target adapter conditions.

## Scope

The opening B3/B4/B6 and D0/D1 comparisons use all 59 recordings. Separate standalone beat and downbeat generations use the same panel. Middle and late targets, artificial controls, position offsets and history interventions use 12 recordings selected by corpus and hash before scoring. Additional 10 and 20 second visible context controls hold the 30 second encoder fixed. The broader 5 second panel contains up to six recordings per corpus and tests positional controls only. The existing 829 question benchmark remains a separate regression reference.

## Implementation contracts

Qwen uses four dimensional position IDs here. The first row tracks physical text positions for mask construction and the other three carry rotary positions. Full attention uses the causal mask. Linear attention uses gated delta recurrence and a causal convolution, with cached states during decoding. The installed implementation masks padding states only when batch size exceeds one and drops the linear mask on cached continuation. A2/A3 and B0 therefore use duplicated batches of two. Layerwise checks test masked values separately from the effect of advancing through masked slots. Explicit positions and cache parity are measured in contracts.json and mask_layers.json.

## Scoring

All generated strings and token IDs are saved before scoring. Teacher forcing scores identical reference strings within each contrast, including EOS. Token categories distinguish timestamps, event types, formatting, mixed tokens and EOS. Historical strict validity is retained. The continuous parser preserves emitted timestamps, with typed recovery for inline joint events and historical fallback for untyped malformed lines. Frame rounded scores are saved separately as frame_f. Scores use continuous one to one matching with inclusive 20, 50 and 70 ms tolerances and minimum total absolute error after maximum cardinality. Recording macro and pooled scores, strict validity, recoverable scores and truncation are separate. Paired intervals use 20,000 recording bootstrap draws with seed 20261223. A 1 pp F50 and 0.02 nat per token margin are the prespecified equivalence bounds. Composition proxy sensitivity is exploratory.

## Additional controls

S1 compares the interval wording with the ordinary question on identical local input. S2 and S3 compare interval versus ordinary wording on identical original full-context musical input. D4c rebases the target timestamps after surrounding-context adaptation, unlike D4. Full-history interventions replay the original 30-second input on four prespecified recordings, with cuts at 5, 15 and 25 seconds; supplied events are excluded from scoring. The short factorial holds the extended context fixed while crossing target representation, visible scope and output history. Its short and long cells use the same interval question.

The 10/20-second duration controls vary visible blocks while holding the 30-second encoder fixed. They do not reproduce separate 10/20-second Explore This encodings. The broader corpus panel tests positional interventions on available five-second development caches, not 30-second recordings. The historical 829-question results are a separate regression reference.
