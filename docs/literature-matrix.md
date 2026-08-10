# Literature matrix

**Status:** living document. First pass compiled 2026-08-02.
**Purpose:** establish the novelty boundary required by Milestone 0 and Gate G00 of
[RESEARCH_PLAN.md](../trackA/RESEARCH_PLAN.md). The question this file must answer is narrow:

> Has any published study demonstrated the full
> **event → body-state → interoceptive update → revised appraisal** loop in a text-only
> autoregressive language model?

Terminology follows [glossary.md](glossary.md). Claim-tier language follows
[claim-boundaries.md](claim-boundaries.md).

---

## 1. Search protocol

Reproducible queries, run against the arXiv API on **2026-08-02**:

| # | Query | Hits inspected |
|---|---|---|
| Q1 | `all:"emotion" AND all:"steering" AND all:"language model"` | 25 of 58 |
| Q2 | `abs:"appraisal" AND abs:"emotion" AND abs:"language models"` | 15 of 31 |
| Q3 | `all:"interoception" AND all:"language model"` | **3 of 3 (exhaustive)** |
| Q4 | `abs:"activation patching" OR abs:"path patching" OR abs:"causal mediation"` | 15 of 416 |
| Q5 | `abs:"embodied simulation" AND abs:"language model"` | 5 of 5 (exhaustive) |

Q3 is the load-bearing result: the intersection of interoception and language modelling is
currently **three papers**, none of which is a mechanistic interpretability study.

**Known coverage limits of this pass.** arXiv only; no ACL Anthology, PubMed, or
psychology-venue search; no citation-graph expansion from the anchor papers; English only.
No query targeted **affective salience** as its own band, so the salience literature invoked by
the Gate G03 `PIVOT` clause is not represented below; L09 covers dimensional valence/arousal,
which is adjacent but not the same construct.
These are recorded as open risks in [decisions/GATE-00.md](../trackA/decisions/GATE-00.md) and are
the first thing to extend if a reviewer challenges the novelty claim.

---

## 2. Matrix — what each study did

Column definitions are in Section 5. `—` means the study does not address that axis.

| ID | Work | Model(s) | Dataset / stimuli | Representation method | Intervention method |
|---|---|---|---|---|---|
| L01 | Tak et al. 2025, *Mechanistic Interpretability of Emotion Inference in LLMs*, ACL 2025, [arXiv:2502.05489](https://arxiv.org/abs/2502.05489) | Multiple families and sizes | Emotion-inference stimuli, appraisal-annotated | Functional localization of emotion representations | Causal intervention on construed **appraisal** concepts to steer generation |
| L02 | Reichman, Avsian & Heck 2025/26, *Emotions Where Art Thou*, [arXiv:2510.22042](https://arxiv.org/abs/2510.22042) | Multiple LLMs | 8 real-world emotion datasets, 5 languages | Hidden-state geometry; low-dimensional emotional manifold; linear probes | Learned intervention module steers internal emotion perception |
| L03 | Jeong 2026, *Extracting and Steering Emotion Representations in Small Language Models*, [arXiv:2604.04064](https://arxiv.org/abs/2604.04064) | 9 SLMs, 124M–3B (GPT-2, Gemma, Qwen, Llama, Mistral) | 20 emotion categories, generation- vs comprehension-based extraction | Emotion vectors; layerwise U-shaped localization (~50% depth) | Activation steering; three regimes (surgical / repetitive collapse / explosive) |
| L04 | Shu, Singh & ElSherief 2026, *Why Are Some Emotions Harder for LLMs?*, [arXiv:2604.25866](https://arxiv.org/abs/2604.25866) | LLMs (emotion inference) | Emotion-recognition benchmarks | Sparse autoencoder causal emotion features | Targeted feature steering; global steering-vector optimization |
| L05 | Sun et al. 2026, *How Emotion Shapes the Behavior of LLMs and Agents*, [arXiv:2604.00005](https://arxiv.org/abs/2604.00005) | LLMs and agents | Reasoning, generation, safety, multi-step agent tasks | Emotion embedded as a structured hidden-state variable (E-STEER) | Representation-level steering; reports non-monotonic emotion–behavior relations |
| L06 | Lin et al. 2026, *On Emotion-Sensitive Decision Making of SLM Agents*, [arXiv:2604.06562](https://arxiv.org/abs/2604.06562) | Multiple SLM families | Game-theoretic decision templates (Diplomacy, StarCraft II, personas) | Steering vectors from crowd-validated emotion-eliciting texts | Activation steering → measures **strategic choice**, not emotion words |
| L07 | Zheng et al. 2026, *Are Emotion and Rhetoric Neurons in LLM?*, ACL 2026, [arXiv:2604.17255](https://arxiv.org/abs/2604.17255) | LLMs | 5 datasets; 6 emotions, 4 rhetorical devices | Neuron identification via multi-dimensional screening | Adaptive neuron masking with dynamic filtering and feedback |
| L08 | Konen et al. 2024, *Style Vectors for Steering Generative LLMs*, EACL Findings, [arXiv:2402.01618](https://arxiv.org/abs/2402.01618) | Generative LLMs | Style/sentiment/emotion texts | Style vectors from recorded layer activations | Activation addition at hidden layers |
| L09 | Wu et al. 2025, *AI shares emotion with humans across languages and cultures*, [arXiv:2506.13978](https://arxiv.org/abs/2506.13978) | Multiple model families | >20 emotion categories; cross-linguistic word-rating behavioural data | Interpretable features; valence/arousal as fundamental axes | Steering vectors derived from human emotion concepts |
| L10 | Keeman 2026, *AIPsy-Affect*, [arXiv:2604.23719](https://arxiv.org/abs/2604.23719) | Dataset paper (model-agnostic) | 480 items: 192 **keyword-free** vignettes (Plutchik ×8) + 192 matched neutral controls | Designed for probing / SAE / patching | Designed for patching, ablation, steering-vector extraction |
| L11 | Xing 2026, *Semantic Primes as Explanans for Emotion in LLMs*, [arXiv:2607.18691](https://arxiv.org/abs/2607.18691) | Llama-1B, Gemma-2B, Gemma-9B, OLMo-7B | NSM semantic-prime explications | Recoverable internal prime directions | Directional intervention; compares prime vs appraisal directions |
| L12 | Zhang et al. 2026, *Interpreting and Enhancing Emotional Circuits in LVLMs*, ICML 2026, [arXiv:2605.21980](https://arxiv.org/abs/2605.21980) | Large vision-language models | Purpose-built visual-emotion dataset | Steering-vector causal attribution; "Adapt–Aggregate–Execute" stages | Information-routing regulation at inference time |
| L13 | Zhan, Ong & Li 2023, *Evaluating Subjective Cognitive Appraisals of Emotions from LLMs*, EMNLP Findings, [arXiv:2310.14389](https://arxiv.org/abs/2310.14389) | Open and closed LLMs | CovidET-Appraisals: 24 appraisal dimensions, 241 Reddit posts | Behavioural only | — |
| L14 | Yongsatianchot, Torshizi & Marsella 2023, *Investigating LLMs' Perception of Emotion Using Appraisal Theory*, ACIIW, [arXiv:2310.04450](https://arxiv.org/abs/2310.04450) | davinci-003, ChatGPT, GPT-4 | Stress and Coping Process Questionnaire (SCPQ) | Behavioural only | Manipulates appraisal variables (controllability, changeability) **in the stimulus** |
| L15 | Bhattacharyya et al. 2025/26, *LLMs show fragile cognitive reasoning about human emotions*, [arXiv:2508.05880](https://arxiv.org/abs/2508.05880) | Many LLMs | CoRE benchmark, appraisal-dimension probes | Behavioural only | — |
| L16 | Broekens et al. 2023, *Fine-grained Affective Processing Capabilities Emerging from LLMs*, [arXiv:2309.01664](https://arxiv.org/abs/2309.01664) | ChatGPT | VAD ratings; OCC appraisal elicitation | Behavioural only (prompting) | — |
| L17 | Yang et al. 2025, *Does Visual Grounding Enhance the Understanding of Embodied Knowledge in LLMs?*, EMNLP Findings, [arXiv:2510.16924](https://arxiv.org/abs/2510.16924) | 30 LMs and VLMs | >1,700 questions over 5 external senses **plus interoception** | Vector comparison + QA | — |
| L18 | Abe, Daikoku & Kuniyoshi 2026, *Interoceptive Divergence in Aesthetic Evaluation*, [arXiv:2605.18759](https://arxiv.org/abs/2605.18759) | LLMs vs human data | Beauty/emotion/**bodily-sensation** questionnaire items | Behavioural only | — |
| M01 | Heimersheim & Nanda 2024, *How to use and interpret activation patching*, [arXiv:2404.15255](https://arxiv.org/abs/2404.15255) | Method tutorial | — | — | Activation patching best practice; metric pitfalls |
| M02 | Zhang & Nanda 2023/24, *Towards Best Practices of Activation Patching*, ICLR 2024, [arXiv:2309.16042](https://arxiv.org/abs/2309.16042) | Method study | Localization / circuit-discovery settings | — | Shows metric and **corruption-method** choice changes conclusions |
| M03 | Geiger et al. 2023–25, *Causal Abstraction*, [arXiv:2301.04709](https://arxiv.org/abs/2301.04709) | Theory | — | Formalizes probing, features, faithfulness | Unifies patching, path patching, mediation, scrubbing, SAEs, steering |
| M04 | Vaidyanathan et al. 2026, *The Curse of Multiple Mediators*, [arXiv:2606.27510](https://arxiv.org/abs/2606.27510) | GPT-2 (IOI) | — | — | Shows the patching estimand mixes natural indirect effect with **interaction effects** |
| M05 | Kramár et al. 2024, *AtP\**, [arXiv:2403.00745](https://arxiv.org/abs/2403.00745) | Large LMs | — | — | Scalable gradient approximation to patching; documents false-negative modes |

---

## 3. Matrix — coverage of the loop axes

Same IDs. This is the table that determines the novelty verdict.

| ID | Body-state manipulation | Bidirectionality (event→body **and** body→appraisal) | Persistence | Code / data availability |
|---|---|---|---|---|
| L01 | No — appraisal concepts, not bodily state | No — event→appraisal only | Not tested | Not stated in abstract |
| L02 | No | No | Stability *across layers* reported; not across neutral tokens | Not stated in abstract |
| L03 | No | No | Not tested | Not stated in abstract |
| L04 | No | No | Not tested | Not stated in abstract |
| L05 | No | No | Multi-step agent behaviour shaped — closest published analogue to persistence, but not measured as token-distance decay | Not stated in abstract |
| L06 | No | No | Cross-round strategic effects; instability reported | Not stated in abstract |
| L07 | No | No | Not tested | Not stated in abstract |
| L08 | No | No | Not tested | Not stated in abstract |
| L09 | No — valence/arousal as *rating* dimensions, not bodily state | No | Not tested | Not stated in abstract |
| L10 | No — but supplies the **keyword-free matched-pair** design this project needs | No | Not tested | HF dataset `keidolabs/aipsy-affect`, MIT |
| L11 | No | No | Not tested | Not stated in abstract |
| L12 | No (visual emotion, not body state) | No | Not tested | Not stated in abstract |
| L13 | No | No | Not tested | GitHub `honglizhan/CovidET-Appraisals-Public` |
| L14 | No — manipulates controllability/changeability | Partial: forward appraisal dynamics over time, behavioural only | Story-level dynamics, behavioural | Not stated in abstract |
| L15 | No | No | Instability across contexts reported | Not stated in abstract |
| L16 | No | No | Not tested | Not stated in abstract |
| L17 | **Yes, as a knowledge probe** — interoception is one benchmark dimension | No | Not tested | Not stated in abstract |
| L18 | **Yes, as a self-report** — bodily-sensation items | No | Not tested | Not stated in abstract |
| M01–M05 | Method papers; no affective content | — | — | Tutorials / method releases |

---

## 4. Targeted search: independent manipulation of the four factors

Milestone 0 requires a specific search for studies that **independently manipulate** external
events, body states, causal attribution, and later appraisal — the misattribution-of-arousal
design transplanted into a language model.

**Result: none located.** The closest approaches, and why each falls short:

| Nearest work | What it manipulates | Missing factor |
|---|---|---|
| L01 | Appraisal concepts, causally | Body state; attribution; the return leg |
| L14 | Appraisal variables in the stimulus | Body state; latent intervention; attribution re-labelling |
| L10 | Emotion vs matched neutral, keyword-free | Body state as a **separate factor** from event; attribution |
| L17, L18 | Interoceptive *content* | Any causal or mechanistic manipulation |
| L06 | Induced emotional state → strategic choice | Event→body leg; attribution; body-state (not emotion) framing |

The unoccupied cell is a **2×2×k factorial** in which external threat, body arousal, and the
stated *cause* of that arousal vary independently, scored by later threat appraisal and action
tendency — exactly the S0–S8 design in Milestone 2 §2.1 of the research plan.

---

## 5. Column definitions

- **Representation method** — how internal structure was recovered (probing, SAE, geometry,
  neuron selection). "Behavioural only" means no internal state was examined.
- **Intervention method** — how causality was tested. Prompt manipulation is *not* an
  intervention method for this column; it is stimulus design.
- **Body-state manipulation** — whether an autonomic or bodily state was varied as an
  independent factor, separately from the event and from the emotion label.
- **Bidirectionality** — whether **both** event→body and body→appraisal were demonstrated.
- **Persistence** — whether influence was measured across intervening neutral tokens
  (see the [persistence](glossary.md#persistence) criterion), not merely across layers.
- **Code / data availability** — recorded only where the source states it. "Not stated in
  abstract" means not verified, **not** unavailable.

---

## 6. Gap analysis

What the literature already establishes, and which this project must therefore **not** claim
as novel:

1. Emotion is linearly decodable and functionally localized in LLMs, including small ones
   (L01, L02, L03).
2. Steering emotion representations causally changes generated text, and in at least one case
   changes downstream *decisions* rather than emotion words (L05, L06).
3. Emotion features can be factorized with sparse autoencoders and steered individually (L04).
4. Appraisal-theoretic structure is partially recoverable and partially misaligned with human
   judgements (L13, L14, L15, L16).
5. The keyword-confound problem is recognized, and at least one matched keyword-free stimulus
   battery exists (L10).

What is **not** established anywhere located:

1. Any study treating **body state as an independent manipulable factor** distinct from both
   the event and the emotion label in a text-only autoregressive model.
2. Any study demonstrating the **efferent leg** — event evidence causally producing a
   body-state prediction *before* bodily words appear.
3. Any study demonstrating **bidirectional** coupling through a shared or aligned mediator.
4. Any study testing **causal attribution** as a moderator of a body→appraisal effect
   (the misattribution manipulation).
5. Any study measuring **persistence across neutral tokens** as a decay curve.

### Consequences for this project

- The novelty claim is the **body-state factor and its bidirectional mediation**, not
  "LLMs represent emotion." That framing is already occupied by L01–L04.
- L10 is a directly reusable control design; Milestone 2 should cite it and adopt the
  matched-pair keyword-free structure rather than reinventing it.
- L03 is the closest prior on the model scale this project targets. Its finding that emotion
  representations sit near ~50% depth is a **registered prior** for candidate layers in
  Milestone 3, not a result this project may claim.
- M02 mandates the plan's two-corruption-strategy rule; M04 mandates reporting the mediation
  remainder and treating interaction effects as a diagnostic rather than noise. Both are
  already required by Milestones 4 and 6.
- L05 and L06 mean that "steering changes behaviour" is **not** a novel finding. Only the
  keyword-free, attribution-moderated, latent-injection version (EXP-008) carries weight.

---

## 7. Maintenance rule

This file is versioned with the project. Adding an entry that occupies one of the five
unoccupied cells in Section 6 **requires** re-opening Gate G00 and recording a new decision in
[decisions/GATE-00.md](../trackA/decisions/GATE-00.md). Novelty is a gate condition, not a one-time
assertion.
