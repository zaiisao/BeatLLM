# Architecture

## Feature contract

`MusicalFeatures` carries named `FeatureStream`s. Each stream exposes values `[B,N,D]`, timestamps `[N]` or `[B,N]`, optional validity `[B,N]`, stream metadata, encoder revision, frame rate, crop duration, and crop origin. Timestamps are excerpt-relative. `crop_features` refuses to slice full-recording bidirectional features unless a named legacy override is requested; the canonical extractor must run on the crop itself.

The current Explore This bridge loads the pinned upstream implementation and frozen checkpoint. It exposes the historical Transformer (1024), Grid (101), and Subgrid (536) streams. The V2 Grid/Subgrid state alignment uses temporal coordinates rather than assumed row indices. V1 remains an explicit historical feature-version option because its 280-state decoding differs.

## Adapter

For stream (s\in\{T,G,S\}), the adapter projects the input feature (x^s_i\) to width 256, adds a learned stream identity and sinusoidal time encoding, concatenates valid tokens in the legacy stream layout, and applies a 2-layer, 8-head Transformer. The output projection maps to the Qwen hidden width. The state-dict names and tensor shapes match the audited historical adapter; its parameter count is 3,139,066. Encoder and language model are frozen.

## Explicit anchors and order

For frame index (i\) at 50 Hz, the string `i/50` formatted to two decimal places and followed by `:` is tokenized by the frozen Qwen tokenizer and looked up in Qwen's native embedding table. Its embedding is followed by the frame latent. Grid and Subgrid latents are ordered by their own recorded coordinates; ties preserve Grid before Subgrid. Optional semantic slots follow auxiliary features at the same time. The full musical sequence precedes the Qwen user-message template and generation prefix. No event label enters this sequence.

The canonical coordinate mode is `v2_crop_relative`: 250 frame latents at times 0.00 through 4.98 seconds for a five-second crop. `legacy_record_absolute` exists only as a named compatibility setting; it does not silently rewrite checkpoint coordinates. Frame/event target quantization is nearest frame, `floor(seconds * 50 + 0.5)`.

## Semantic option

The optional posterior representation decodes the official 280-state joint distribution into beat and downbeat marginals. With (p_{DB}\le p_B\), the native mixture is

`(1 - p_B) * e_REST + (p_B - p_DB) * e_beat + p_DB * e_ONE`.

The token IDs, embedding lookup, marginalization, and slot coordinates follow the historical V2 implementation. Neutral and numerical-projection modes are retained for compatibility. None is the canonical default or established as superior.

## Targets, loss, and generation

Task modules own exact questions and response formats. Training concatenates prompt and response embeddings and computes causal cross-entropy only at response positions, including the supervised tokenizer EOS. Generation uses greedy decoding by default and explicitly stops at the same tokenizer EOS ID. Strict and recoverable parsing are reported separately. The backbone wrapper isolates chat template, tokenization, input embeddings, and generation from adapter code.

## Compatibility boundary

Historical feature layout, coordinates, precision, and upstream revisions are checkpoint-specific. V1 features or full-recording context cannot be silently substituted for V2 crop-local features. Checkpoints contain the adapter and optional module state; exact resume is possible only when optimizer, scheduler, sampler, and RNG state are present. See the compatibility manifest and migration report for paths and hashes that remain unavailable locally.
