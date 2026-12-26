# Retrieval-based CSLR (Route B)

## Goal

Build a retrieval-based continuous sign language recognizer outside the
original FD-XMP classifier path. The model does not use a fixed linear
classifier over temporal features. Every output class is retrieved from a
visual prototype memory and a lexical text-prototype memory.

## Architecture

```text
video
  -> ResNet18 frame encoder OR R3D-18 video encoder
  -> TemporalConv
  -> Temporal Transformer
  -> CrossFrameMemoryDecoder (optional)
  -> normalized frame queries
  -> visual prototype retrieval (multiple slots per gloss)
  -> lexical text-prototype retrieval
  -> tail-aware text/visual gate
  -> CTC logits
```

The model has no `classifier` module or fixed `[D, C]` classifier weight. The
non-blank class logits are computed from cosine similarity between frame
queries and:

- a trainable visual memory with `retrieval_slots` vectors per gloss;
- frozen lexical n-gram embeddings projected into the visual feature space.

The blank class is represented by a learned scalar logit. The text gate is
higher for lower-support classes using the training split prior, so rare
glosses can lean on lexical evidence while common glosses rely more on visual
evidence.

`CrossFrameMemoryDecoder` adds a sequence-level memory bottleneck. Learned
memory queries attend over all valid frames to form a compressed cross-frame
memory; every frame then cross-attends to that memory through a gated residual
decoder. Padding frames never contribute to memory retrieval, and the
decoder's output is directly consumed by the retrieval head and CTC path.

The visual memory is initialized from the text prototypes. This gives every
gloss, including rare glosses, a meaningful starting point without training a
fixed classifier.

The R3D-18 option loads Kinetics-400 weights and preserves temporal resolution
at a 4x reduction by keeping the final 3D stage's temporal stride at one.
This gives the sequence model more frames for short/low-resource glosses while
still benefiting from pretrained spatio-temporal features.

## Objective

```text
L = L_seq_ctc + L_conv_ctc
    + 0.02 * L_retrieval_alignment
    + 0.01 * L_text_alignment
    + 0.0001 * L_memory_regularization
```

- `L_seq_ctc`: CTC supervision on transformer-retrieved frame logits.
- `L_conv_ctc`: CTC supervision on convolutional-retrieved frame logits.
- `L_retrieval_alignment`: confidence-gated, tail-weighted alignment between
  CTC posterior occupancy and retrieval logits.
- `L_text_alignment`: keeps the first visible prototype slot anchored to its
  lexical text prototype.
- `L_memory_regularization`: bounded norm regularization on visual memory.

## Configuration

```text
configs/retrieval_cslr_split.yaml
configs/retrieval_cslr_memdec_split.yaml
configs/retrieval_r3d_memdec_split.yaml
```

The model entry point is `retrieval_network.RetrievalCSLRModel` and the memory
head is `modules.retrieval_head.RetrievalHead`.

## Protocol

- Use the existing locked PHOENIX-2014 split manifest.
- Select checkpoints on `D_cal`.
- Use `D_sel` only for candidate selection.
- Keep `D_test` sealed until the candidate is frozen.
- Report WER, head/middle/tail recall, macro F1, ECE/NLL when available, and
  per-class retrieval diagnostics.

## Extension points

- Replace ResNet18 with a frozen video foundation encoder or LoRA adapters.
- Register new gloss text embeddings without retraining a fixed classifier.
- Add hierarchical gloss-confusion memory and multi-positive retrieval slots.
- Evaluate unseen gloss transfer by leaving selected tail classes out of
  visual-memory updates while retaining their text memories.
