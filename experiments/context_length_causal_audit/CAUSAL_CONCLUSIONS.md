# Causal conclusions

All estimates below are development results. F50 differences are recording macro percentage points with paired 95% intervals. The primary panel has 59 recordings; most interventions have 12, and the original full-history test has four. The latter intervals are especially unstable.

| Question | Evidence classification | Finding |
|---|---|---|
| 1. Physical sequence length alone? | Experimentally unidentifiable | A masked prefix advances recurrent state. At 30 s A2−A0 was +0.3 beat [−0.2, 1.1], +2.8 downbeat [0, 8.3], but masking between target and question (B0) lost 32.0/38.0 points versus B6. Neither isolates length from state and distance. |
| 2. Independent positional effects? | Partially supported | Uniform offsets and relative gaps alter some outputs. At 30 s A4−A0 was −1.0 beat [−4.1, 1.2], +2.2 downbeat [−1.7, 8.3]. No large consistent positional penalty was resolved; equivalence was not shown. |
| 3. Visible context interferes with fixed retrieval? | Supported | B4−B6 reduced downbeat F50 by 10.70 [−18.71, −3.28] and target log probability by 0.0382 nats/token. The beat difference was +1.71 [−4.32, 7.46]. This is the joint effect of visible music and question distance. |
| 4. Is interference specific to unrelated music? | Not supported | Correct minus unrelated music was +3.23 beat [0.26, 6.72], −3.60 downbeat [−10.89, 2.95]. Both forms can burden the interval task. Donors match count and norm, not tempo. |
| 5. Interval instruction penalty? | Partially supported | On identical local input S1−D0 was −3.22/−2.61 points; on full input S2−S3 was +6.68/+2.94, with wide intervals. Both reduced target likelihood. Wording matters; no single penalty applies to all paths. |
| 6. Previous output errors propagate? | Supported | On the short suffix C3−C2 displacement lost 31.94 downbeat points [−56.94, −9.72]. The original full path shows a smaller immediate likelihood effect that can decay. Omission and insertion alter counts and sometimes token length. |
| 7. Does correcting history remove the deficit? | Not supported | Short suffix oracle gains were +27.96/+52.78 points, but full-path oracle beat gains at cuts 5/15/25 were +18.0/+5.7/+27.4 and downbeat gains −16.8/−3.0/+17.3. Four recordings cannot establish full recovery. |
| 8. Does global adapter context impair tracking? | Partially supported | D1−D0 was −1.48 beat [−2.95, −0.28], −3.17 downbeat [−6.08, −0.90]. D2 and D3 separate attention blocking and time coordinates on 12 recordings; effects do not uniquely assign the full deficit to attention. |
| 9. Quantitative explanation of 30/5/5? | Partially supported | The historical stitched gain was +8.09/+11.37 points. Fixed target, scope, adapter and history effects have different populations and units of intervention. They cannot be added to recover that gain. |
| 10. Unresolved mechanisms? | Inconclusive | Pure physical length, exact recurrent versus attention contributions, and generality of history effects remain unresolved. The 12-recording factorial intervals do not resolve interactions. |
| 11. New local/global architecture? | Not supported | Existing local inference already improves tracking. Small adapter effects, weak geometry associations and mixed interactions do not justify training a new architecture. |
| 12. Smallest next intervention? | Partially supported | Compare existing blocked and local adapter paths over identical stitched windows and coordinates, then evaluate metrical questions on the generated events. Keep models frozen. This is a proposed check only. |

## Reading the controls

A1 changes rotary translation; A4 changes relative distance. A2/A3 use two identical batch rows because the installed linear attention implementation treats masks differently at batch size one. In the layer check, masked values had no effect when changed, but masked slots themselves changed the state compared with removing them. Cached versus full top-token agreement was 3/3, without bitwise hidden parity.

B3/B4 compare naturally encoded donor and surrounding music at matched token count, while B6 removes the surrounding tokens. B1/B2/B5 are artificial exploratory controls. B0 is not equivalent to removing context. Target hashes and question hashes are checked in verification.json.

C1 replays the model's own tokens; C2 supplies reference events; C3–C7 alter time, event count, type or format; C8 uses local model outputs. Only the generated suffix is scored. Correct prefixes provide information unavailable to an audio-only system. The audio neutralization check on six recordings found higher actual than donor target log probability for both own and oracle histories (+0.258 and +0.262 nats/token at 2.5 s); the interaction was uncertain. This is evidence of audio sensitivity, not proof that all oracle gains are audio grounded.

For full-history token analysis, C2−C1 at 15 s improved timestamp log probability by 0.147 nats/token [0.068, 0.256], but EOS log probability fell by 1.034 [−1.891, −0.177]. A displaced prefix at 25 s reduced the first event's mean token log probability by 0.264, while the fourth and later events changed by approximately zero. See full_token_contrasts.json for intervals and separate token categories. Free generation and teacher forcing can disagree.

The historical readout is a diagnostic of accessibility, not proof of information destruction. Its frame accuracy and meter accuracy move in different directions. Small non-ASAP samples and repeated development use preclude a broad corpus claim. Composition proxy intervals and leave-one-corpus-out results are in strata.json. All intervals use 20,000 paired recording draws; equivalence requires the entire interval inside the prespecified margin, as recorded in equivalence.json.
