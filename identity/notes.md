# Research notes for the identity page (connectors: alphaXiv, SciSpace, Consensus, Lacuna, web)
Consensus result requires its upgrade line at the end of the chat reply:
"Upgrade to Consensus Pro to include more data like study design and key takeaways for every result.: https://consensus.app/pricing/?utm_source=claude_desktop"

## Candidates found (to verify)
- 2510.24709 Does Object Binding Naturally Emerge in Large Pretrained ViTs? (IsSameObject probe)
- 2611.17240 Objects as Addresses: Instance Binding in ViT Attention (2026)
- 2610.00006 Emergent Object Binding Has a Finite Spatial Horizon (2026)
- 2603.22278 Dual Mechanisms of Spatial Variable Binding in VLMs (2026)
- 2604.21139 Slot Machines: How LLMs Keep Track of Multiple Entities (Anthropic 2026)
- 2606.08644 Retrieval-conditioned rebinding circuit, dynamic entity tracking in LLMs (2026)
- Saravanan, Tapaswi, Gandhi 2025: Investigating Mechanisms for In-Context Vision Language Binding (binding IDs in VLMs)
- Neo, Ong, Torr 2024: Towards Interpreting Visual Information Processing in VLMs (object tokens; >70% drop)
- Kang, Chen, Gkioxari 2026: Linear Mechanisms for Spatiotemporal Reasoning in VLMs (spatial IDs bound to text)
- 2509.17588 Attention heads for image-to-text flow in LVLMs; 2607.03358 Pathways of visual info flow
- 2605.19792 Mechanisms of object localization in VLMs (containerization; heads early-mid layers)
- 2511.05923 Causal tracing of object representations in LVLMs (FCCT, IRI)
- IDA-VLM (ICLR 2025) ID-aware LVLM
- 2604.10527 STORM: End-to-End RMOT in Videos (Northeastern, Amazon)  <- his dataset
- 2307.15700 MeMOTR; 2105.03247 MOTR; 2101.02702 TrackFormer; 2203.16761 MeMOT
- 2601.14724 HERMES KV cache as hierarchical memory; 2611.18718 Editable Video Context (shift cached key positions)
- 2609.38900 MEMO entity-aware memory streaming video
- Consensus: DeepSORT (Wojke 2017), Contrastive Learning for MOT with Transformers (De Plaen 2024)

## Verified (read)
### STORM 2604.10527 (Lu et al., Amazon/Northeastern) — his dataset
- End-to-end LLaVA-style MLLM (8B base, NaViT encoder); outputs plain text: "Object 1: Frame 1: [x1,y1,x2,y2], Frame 2: [...] ...; Object 2: ..." absolute coords.
- Empty box when object not visible (occlusion / out of frame). CoT: ground all objects in frame 1, then track.
- Long videos: split into clips; stitch tracklets by feeding previous clip's predicted boxes as prompts to the next clip.
- Identity = the "Object k" index in generated text (order of first grounding). Task-composition learning (grounding + SOT + RSOT, then RMOT).
- STORM-Bench: 15.7K videos, 251K images, 0.2M expressions, 73.7K tracked objects, ~3 instances/expression, 80 classes. Metrics HOTA, IDF1, MOTA, IDsw.
- Table 4: STORM HOTA 66.7, AssA 82.6, IDF1 78.3, IDsw 183; Qwen2.5-VL + OC-SORT HOTA 37.9 IDsw 2767.
- Limits: >10 targets or very long videos hard (output length grows); ~3 FPS decode.
### IsSameObject 2510.24709 (Li, Salehi, Ungar, Kording; NeurIPS 2025)
- Quadratic probe sigma(x^T W1^T W2 y + b) decodes "same object?" from patch pairs; 90.2% (DINOv2-L, baseline 72.6%), peak mid layers (~0.78 depth).
- Linear < quadratic; pairwise > pointwise identity/class; distributed (full > diagonal); low-dimensional binding subspace: h = f(features) + b(binding).
- DINO strongest, CLIP and supervised clear, MAE weak -> acquired via objective.
- Mid layers separate identical objects (uses position); later layers merge same-class objects (identical cars collapse) as positional info decays.
- Attention at l+1 correlates with IsSameObject at l (r ~ 0.16-0.20); shuffling binding vectors hurts segmentation & raises DINO loss.
### Saravanan, Tapaswi, Gandhi — Investigating Mechanisms for In-Context Vision Language Binding (CVPR 2025 MIV workshop; openreview C7amucDJII)
- LLaVA-OneVision-7B, synthetic Shapes task; causal mediation (activation swapping); factorizability + position independence + mean interventions.
- VLMs assign a binding ID shared by an object's image tokens and its text references; binding vectors in a shared subspace; mean-vector intervention flips answers ~100%; random vectors fail.
### Kang, Chen, Gkioxari — Linear Mechanisms for Spatiotemporal Reasoning in VLMs (ICLR 2026; openreview 2zXRGiorSu)
- Spatial IDs: linear components bound to the object's TEXT tokens in early-middle layers ("modality switch"); reasoning then happens in text space.
- Temporal IDs analogous in video models (MVBench). Steering with spatial IDs: 64.4% median belief swap vs 29.5% random. Spatial loss in training: COCO-Spatial 85% -> 91%.
### MOTIP — Multiple Object Tracking as ID Prediction (Gao et al., CVPR 2025)
- Learnable ID dictionary of K ID embeddings; IDs randomly assigned per trajectory during training (so IDs are labels, not instances); historical detections + ID embeddings = context; ID decoder classifies current detections into ID labels (or newborn). Trajectory augmentation: random occlusion, random switches.
- DanceTrack 69.6 HOTA, SportsMOT 72.6, BFT 70.5.
### Neo et al. — Towards Interpreting Visual Information Processing in VLMs (ICLR 2025; openreview chanJGoa7f)
- LLaVA-1.5 (+ checks on LLaVA-Phi and Qwen2-VL). Object info is localized: ablating object tokens (+1 buffer) -> 71.8% drop in description acc, 86.7% drop in VQA.
- Logit lens: 23.7% of object patch tokens decode to the right class word, peaking ~layer 25/33.
- Attention knockout: final token reads object tokens directly in mid-late layers (no summary token).
### Existence confirmed via alphaXiv/Lacuna results (IDs)
- Feng & Steinhardt 2310.17191 How do LMs bind entities in context? (UC Berkeley 2023)
- 2409.05448 Representational analysis of binding in LMs; 2510.06182 Mixing mechanisms (retrieve bound entities); 2305.02363 Entity tracking in LMs; 2402.14811 Fine-tuning enhances existing mechanisms (entity tracking)
- 2604.21139 Slot Machines (Anthropic 2026): how multiple entities are represented across token positions (abstract only seen)
- 2606.08644 retrieval-conditioned rebinding circuit (update bindings as state changes)
- Sa2VA 2501.04001 (SAM2 + MLLM, [SEG] token); LISA 2308.00692; VideoLISA 2409.19603; SAM 2 2408.00714; SAM 3 2511.16719
- Gist tokens 2304.08467; ICAE 2307.06945 (memory slots)
- MOTR 2105.03247; MeMOTR 2307.15700; TrackFormer 2101.02702; MeMOT 2203.16761
- HERMES 2601.14724 (KV cache as hierarchical memory, streaming video); Editable Video Context 2611.18718 (adjusts positions of cached keys for surviving tokens, mid-context KV reuse)
- MEMO 2609.38900 entity-aware memory streaming video; ReferGPT 2504.09195; YesTrack 2609.02318
- Interpreting attention heads image-to-text 2509.17588; Pathways of visual info flow 2607.03358; Object localization mechanisms 2605.19792; FCCT causal tracing 2511.05923
- Consensus: DeepSORT (Wojke 2017); Contrastive Learning for MOT with Transformers (De Plaen 2024, WACV)
### Verified via WebFetch (user approved), links live:
- arxiv.org/abs/2604.21139 Slot Machines (Bogdan & Lindsey): multi-slot probing; a token's residual stream holds orthogonal "current-entity" and "prior-entity" slots; prior slot supports entity-level induction and conflict detection; only current slot used for factual retrieval (info present != info used); open models near chance when two bindings forced onto one token.
- arxiv.org/abs/2611.17240 Objects as Addresses (Sabri, Bilodeau, Saunier, Bouachir): instance separation stronger in attention routing (query-key) than token content; "attention address" shared by patches of one individual; identical duplicates get separate, movable addresses; 8 ViTs; editing query component at a head redirects attention to another individual (causal); grouping by query component FG-ARI 0.615 vs 0.289 for final-layer features (which merge same-category instances).
- arxiv.org/abs/2611.18718 Editable Video Context (Wang, Xu): keeps KV cache of surviving segments and rotates each segment's keys by a single offset applied to all three M-RoPE components (t, h, w) in Qwen2.5-VL; content-hashed cache skips re-running the ViT; Qwen2.5-VL-7B needle-in-video tests: fewer prefill tokens, lower rebuild latency, usually same answer.
- arxiv.org/abs/2603.22278 Dual Mechanisms of Spatial Variable Binding in VLMs (Cui, Prakash, Messica, Raina, Bau, Torralba, Rott Shaham): LM backbone mid layers represent content-independent spatial relations over object tokens (secondary); vision encoder is the dominant source of spatial info, spread across visual tokens incl. background; amplifying vision-derived spatial representations fixes binding failures (COCO).
## Links verified by opening (WebFetch), Dec 1 2026
arxiv.org/abs/: 2604.10527 STORM · 2510.24709 IsSameObject · 2611.17240 Objects as Addresses · 2603.22278 Dual mechanisms · 2604.21139 Slot Machines · 2611.18718 Editable Video Context · 2310.17191 Feng&Steinhardt · 2408.00714 SAM 2 · 2307.15700 MeMOTR · 2105.03247 MOTR · 2501.04001 Sa2VA · 2308.00692 LISA · 2601.14724 HERMES · 2307.06945 ICAE · 2304.08467 Gist · 2601.12626 Kang et al. (with Perona) · 2410.07149 Neo et al. (Neo, Ong, Torr, Geva, Krueger, Barez) · 2403.16848 MOTIP (Gao, Qi, Wang) · 1703.07402 DeepSORT · 2502.13923 Qwen2.5-VL report · 2511.21631 Qwen3-VL report
NOT opened (approval timed out): openreview C7amucDJII (Saravanan) -> cite without link; consensus/openreview/cvf links -> not used.
