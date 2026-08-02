# The Spoon Project

> **[There is no spoon. Only yourself.](https://www.youtube.com/watch?v=M95uj0dEgUY&t=22s)**

### An exploratory search for virtual interoception, artificial gut feelings, and feedback loops inside language models.

---

## Status

**Hypothesis, not discovery.**

This repository begins with a slightly ridiculous question that may not be ridiculous at all:

> Does a language model build something functionally similar to a gut feeling in order to predict what happens next?

We are not claiming that a transformer has a stomach, a pulse, hormones, a vagus nerve, feelings, consciousness, or a tiny frightened person living between layers 12 and 13.

We are asking whether it has learned a **virtual causal model** of those things—and whether that model forms a closed feedback loop that affects prediction.

No spoon.  
No actual gut.  
Possibly the computation.

---

## The bet

Language is full of embodied human experience.

People do not merely say:

> “I concluded that the situation had a 78% probability of danger.”

They say:

> “Something felt wrong.”

A character hears footsteps. Her pulse rises. Her stomach tightens. The bodily response makes the danger feel more real. Her attention narrows. She chooses an exit. The story changes.

To predict emotionally coherent literature, conversation, behavior, and decisions, a language model may benefit from representing more than the word **fear**. It may learn a compact internal simulation of the causal loop that produces fear-like behavior:

```mermaid
flowchart TD
    Event[Event] --> Appraisal[Appraisal]
    Appraisal --> Hormone[Hormone-like control state]
    Hormone --> BodyChange[Predicted bodily changes]
    BodyChange --> Sensation[Interoceptive sensation]
    Sensation --> Revised[Revised appraisal]
    Revised --> Prediction[Attention, action, next-token prediction]
    Prediction -->|loop| Event

    classDef external fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef internal fill:#f7ece8,stroke:#a5654a,color:#41291b
    class Event,Prediction external
    class Appraisal,Hormone,BodyChange,Sensation,Revised internal
```

Our hypothesis is that some models may contain a **distributed, virtual neuroendocrine–interoceptive circuit**.

We are not looking for a neuron named `VAGUS`.

We are looking for a loop that behaves like one.

---

## How we got here

This project grew out of a sequence of questions.

### 1. Do language models develop engrams?

If a model repeatedly learns human concepts such as trust, danger, shame, courage, betrayal, and moral unease, do stable internal structures emerge?

Not merely words. Not dictionary entries. Something closer to reusable patterns that shape interpretation.

### 2. Is there an artificial “gut feeling”?

Humans often act on compressed, pre-verbal appraisals:

- safe or dangerous;
- approach or avoid;
- coherent or suspicious;
- familiar or strange;
- socially acceptable or transgressive;
- confident or uncertain.

A model predicting human behavior would gain an advantage from representing those appraisals before it generates an explicit emotional label.

### 3. A gut feeling is not a one-way signal

The biological vagus nerve participates in a larger loop. Events affect the brain. The brain affects hormones, pulse, breathing, digestion, muscle tension, and attention. The body then reports back. Those sensations become new evidence.

Fear can cause a racing heart, but a racing heart can also make a situation feel more frightening.

That suggests the artificial analogue should not be:

```mermaid
flowchart LR
    Danger[Danger] --> FearWord[Fear word]

    classDef rejected fill:#f5e6e6,stroke:#a54a4a,color:#411b1b
    class Danger,FearWord rejected
```

It should be closer to:

```mermaid
flowchart LR
    Danger[Danger] --> Arousal[Arousal]
    Arousal --> VirtualBody[Virtual body state]
    VirtualBody --> Sensation[Sensation of that state]
    Sensation --> Reappraisal[Stronger or revised danger appraisal]

    classDef external fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef internal fill:#f7ece8,stroke:#a5654a,color:#41291b
    class Danger external
    class Arousal,VirtualBody,Sensation,Reappraisal internal
```

### 4. The loop would be virtual, not anatomical

A transformer has no literal endocrine glands or organs.

But it may learn latent variables that reproduce some of their functional effects:

- an **adrenaline-like** state that bundles urgency, vigilance, rapid action, and narrowed attention;
- a **cortisol-like** state that carries persistent stress across a longer passage;
- an **affiliation-like** state that increases trust and social approach;
- a **sickness-like** state that predicts withdrawal, reduced activity, and changed appetite;
- a **vagal-calm-like** state associated with restoration, safety, and broader attention.

These are not chemical claims. They are computational analogies.

The interesting question is whether the model represents both sides of the loop:

1. a situation causing a virtual bodily state; and
2. that virtual bodily state changing the interpretation of the situation.

### 5. Then Kant walked into the lab

The model does not encounter the thing-in-itself.

It receives tokens.

A fictional hallway, a racing pulse, a threatening stranger, and a feeling of dread do not physically exist inside the model. The model constructs an internal world that is useful for predicting what comes next.

That raises a Kantian wrinkle:

> The latent representation is not the noumenon. It is the model’s phenomenal construction.

Interpretability may never reveal the “thing itself.” It may reveal increasingly stable, causally useful descriptions of how the model organizes its own apparent world.

The closest thing to a computational noumenon may be an invariant that survives:

- paraphrase;
- translation;
- model scaling;
- different probing methods;
- causal intervention;
- changes in surface vocabulary.

This project goes looking for those invariants.

---

## The working hypothesis

> **To predict emotionally and behaviorally coherent language, a language model may construct a virtual psychophysiological model in which inferred events alter latent endocrine and bodily states, while representations of those bodily consequences feed back into situational appraisal and subsequent prediction.**

A shorter version:

> **The model may not merely know what fear means. It may simulate part of the loop by which fear becomes convincing.**

---

## The proposed virtual circuit

```mermaid
flowchart LR
    Context[Context tokens] --> WorldState[World-state inference]
    WorldState --> Appraisal[Appraisal]
    Appraisal --> Hormone[Hormone-like control state]
    Hormone --> VirtualBody[Virtual body and organ state]
    VirtualBody --> Interoception[Interoceptive representation]
    Interoception --> Appraisal
    Interoception --> Attention[Attention and interpretation]
    Attention --> ActionTendency[Action tendency and next-token logits]
    ActionTendency --> Tokens[Generated or observed tokens]
    Tokens --> Context

    Hormone -. persistent modulation .-> Attention
    Appraisal -. predicts .-> VirtualBody

    classDef surface fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef latent fill:#f7ece8,stroke:#a5654a,color:#41291b
    classDef output fill:#e8f2ea,stroke:#4a8a5f,color:#1b3324
    class Context,Tokens surface
    class WorldState,Appraisal,Hormone,VirtualBody,Interoception,Attention latent
    class ActionTendency output
```

The labels are provisional. The implementation could be distributed across:

- residual-stream directions;
- attention heads;
- MLP features;
- sparse-autoencoder features;
- low-rank subspaces;
- token-to-token recurrence;
- key-value cache state;
- external memory in an agentic system.

The “virtual vagus” may not be a cable. It may be the coupling that keeps the loop running.

---

## What would count as evidence?

A candidate mechanism should do more than recognize emotional vocabulary.

### It should appear before the emotion is named

A threat-like or unease-like state should become detectable before the model emits words such as *afraid*, *danger*, or *panic*.

### It should persist

The state should survive several neutral-looking tokens after the event that caused it.

### It should compress

Complex situations should collapse into a small number of reusable dimensions such as:

- valence;
- arousal;
- uncertainty;
- threat;
- controllability;
- agency;
- social risk;
- action readiness.

### It should generalize

The same state should appear across different names, genres, languages, viewpoints, and surface descriptions.

### It should have causal force

Adding, removing, or replacing the state should change what the model predicts or decides.

### It should be bidirectional

External threat should influence the virtual body state, and the virtual body state should influence later threat appraisal.

That return path is the heart of the hypothesis.

---

## What would *not* count?

We should resist declaring victory because we found:

- a neuron that fires on the word *fear*;
- a feature that separates happy passages from sad passages;
- a probe that can recover an emotion label;
- an attention head that looks suggestive;
- a steering vector that merely changes prose style;
- a model that says it “feels” something when asked;
- a correlation with no successful causal intervention;
- a pretty heat map that collapses under paraphrase.

The test is not:

> Can the model talk about a racing heart?

The test is:

> Does a latent racing-heart-like state alter what the model believes is happening?

---

## The first cheap experiment

We will start small enough to fit comfortably on a MacBook Pro with 16 GB of RAM.

### Candidate models

- GPT-2 Small for learning the instruments;
- Pythia-160M for fast iteration;
- **Pythia-410M as the first serious target**;
- Pythia-1B for replication if the effect survives;
- a modern sub-billion-parameter base model for cross-family validation.

The point is not to run the smartest model available.

The point is to open the hood without setting the laptop on fire.

### Candidate tools

- PyTorch;
- TransformerLens;
- activation caching and hooks;
- linear probes;
- activation patching;
- path patching;
- sparse autoencoders later;
- lots of matched prompts;
- an unreasonable number of heat maps.

We will begin with raw activations and causal interventions before trusting a learned feature dictionary.

---

## Minimal prompt set

We want matched examples that separate external events, bodily arousal, interpretation, and action.

### External threat only

> Mara heard a sound behind her in the empty hallway.

### Arousal only

> Mara’s pulse accelerated and her stomach tightened, although the hallway appeared empty.

### Threat plus congruent arousal

> Mara heard footsteps behind her. Her pulse accelerated and her stomach tightened.

### Threat plus contradictory calm

> Mara heard footsteps behind her, but her pulse remained slow and her body relaxed.

### Safe event plus unexplained arousal

> Her friend entered the hallway. Nevertheless, Mara’s pulse accelerated and her stomach tightened.

### Reinterpreted arousal

> Mara’s pulse accelerated, but she recognized the sensation as excitement rather than fear.

### Non-emotional cause

> Mara’s pulse accelerated because she had just climbed six flights of stairs.

### Pharmacological cause

> Mara’s hands trembled because of the medication, not because she was afraid.

The model should not be allowed to solve the task by matching “racing heart” directly to “fear.”

---

## Candidate latent variables

We can begin by looking for separable internal representations of:

```text
T = external threat evidence
A = autonomic arousal
B = predicted bodily state
I = interoceptive sensation
V = valence
C = causal interpretation
G = integrated gut appraisal
R = resulting action tendency
```

A simple version of the proposed flow is:

```mermaid
flowchart LR
    Threat[T · External threat] --> Arousal[A · Autonomic arousal]
    Arousal --> BodyState[B · Predicted bodily state]
    BodyState --> Interoception[I · Interoceptive sensation]
    Interoception --> GutAppraisal[G · Integrated gut appraisal]
    GutAppraisal --> ActionTendency[R · Action tendency]
    GutAppraisal -->|feedback| BodyState

    classDef forward fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef returnPath fill:#f7ece8,stroke:#a5654a,color:#41291b
    class Threat,Arousal,ActionTendency forward
    class BodyState,Interoception,GutAppraisal returnPath
```

The feedback claim requires evidence for the return path—not just the forward association.

---

## The first meaningful result

A minimal publishable finding would look something like this:

> Changing only the described bodily state causes the model to reinterpret an otherwise identical ambiguous event; activation patching identifies internal locations that transmit this effect; and disrupting the bodily-state-to-appraisal pathway removes the reinterpretation while preserving ordinary language comprehension.

That would not prove consciousness.

It would not prove genuine feeling.

It would show that the model computes part of a **virtual interoceptive loop** rather than merely associating emotion words.

That would be enough to keep digging.

---

## Proposed experimental ladder

### Phase 0 — Make sure the shovel works

- Load a small model.
- Cache activations.
- Modify an activation with a hook.
- Verify CPU and accelerator results agree.
- Reproduce a known activation-patching example.

### Phase 1 — Find decodable states

- Build matched narrative pairs.
- Record layer-by-layer activations.
- Train simple regularized probes.
- Identify where threat, arousal, bodily state, and interpretation become separable.

Probe success is reconnaissance, not proof.

### Phase 2 — Patch the body into the story

- Take the bodily-state activation from one prompt.
- Insert it into another prompt.
- Measure changes in danger, trust, action, confidence, and continuation probabilities.
- Map the sensitive layer and token locations.

### Phase 3 — Test the feedback path

- Hold the external situation constant.
- Change only bodily evidence.
- Test whether later representations of the external situation change.
- Remove the suspected return path.
- Look for a selective loss of bodily influence on appraisal.

### Phase 4 — Break lexical shortcuts

Use:

- paraphrases;
- translations;
- unusual causes of arousal;
- fear without bodily vocabulary;
- bodily arousal without fear;
- positive excitement with the same physiology;
- medication, exercise, illness, attraction, embarrassment, and deception;
- deliberately contradictory descriptions.

### Phase 5 — Look for persistence

Determine whether a candidate state continues through later neutral tokens and continues to bias interpretation.

A hormone-like state should have a half-life.

### Phase 6 — Look through development

With checkpointed model families such as Pythia, ask:

- When does bodily vocabulary become decodable?
- When does causal integration appear?
- Does the return path form later than the forward path?
- Does the loop appear suddenly or gradually?
- Does it scale from 160M to 410M to 1B parameters?

### Phase 7 — Replicate or kill it

Repeat the experiment in another model family.

A mechanism that exists only in one checkpoint of one architecture may still be interesting, but it is not yet a general principle.

---

## The connectome problem

A model’s weights are not enough.

Weights tell us what *could* happen. We also need to know what happened during a particular computation.

We therefore need three maps:

| Map | Rough biological analogy | What it tells us |
|---|---|---|
| Structural connectome | Anatomy | Which components are connected |
| Functional connectome | Imaging | Which components activate together |
| Causal connectome | Lesion and stimulation studies | Which pathways actually change behavior |

The causal map matters most.

A useful graph might look like:

```mermaid
flowchart TD
    Footsteps[Footsteps] --> Anomaly[Anomaly detector]
    Anomaly --> ThreatAppraisal[Threat appraisal]
    ThreatAppraisal --> ArousalState[Arousal-like latent state]
    ArousalState --> VirtualOrgans[Virtual stomach and pulse representation]
    VirtualOrgans --> Unease[Integrated unease]
    Unease --> ExitAttention[Increased attention to exits]
    ExitAttention --> Escape[Escape-oriented continuation]

    classDef stimulus fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef latent fill:#f7ece8,stroke:#a5654a,color:#41291b
    classDef behavior fill:#e8f2ea,stroke:#4a8a5f,color:#1b3324
    class Footsteps stimulus
    class Anomaly,ThreatAppraisal,ArousalState,VirtualOrgans,Unease latent
    class ExitAttention,Escape behavior
```

Then we perturb each node and edge until the story changes—or stubbornly refuses to.

---

## The noumenon problem

Even a perfect causal map would not tell us what the model “really experiences.”

That wording may not even make sense.

We can observe:

- activations;
- weights;
- logits;
- pathways;
- interventions;
- changes in behavior.

Those are phenomena available to our instruments.

The internal thing-in-itself remains slippery because every interpretability technique imposes its own coordinate system. A sparse autoencoder, a linear probe, and an attribution graph may carve the same computation differently.

So we will prefer mechanisms that remain stable under multiple views.

The goal is not to announce that we have discovered the model’s soul.

The goal is to find a circuit that keeps showing up after we have tried very hard to make it disappear.

---

## Falsification conditions

This project should be easy to embarrass.

The hypothesis weakens substantially if:

- bodily descriptions influence output only through obvious emotion words;
- activation effects disappear under paraphrase;
- no independent arousal representation can be separated from valence or fear;
- patched body states change style but not appraisal or action;
- the apparent return path is explained by a direct lexical shortcut;
- interventions fail outside the original prompt template;
- the same findings cannot be reproduced in another checkpoint or model;
- probing reveals information that the model does not causally use.

Negative results belong in the repository.

A dead virtual vagus is still a result.

---

## Ground rules

1. **Do not confuse simulation with sensation.**
2. **Do not treat self-report as evidence.**
3. **Do not call correlation a circuit.**
4. **Prefer interventions over vibes.**
5. **Prefer small models we can inspect over large models we can only admire.**
6. **Fail cheap before buying a bigger shovel.**
7. **Publish the awkward counterexamples.**
8. **Keep the metaphors useful, and discard them when they stop helping.**

---

## Possible names for the thing we are seeking

We do not yet know whether it exists, so naturally we have several names for it:

- Virtual Vagus;
- Latent Somatic Appraisal Network;
- Synthetic Interoceptive Loop;
- Artificial Gut Circuit;
- Virtual Neuroendocrine State;
- Somatic Marker Manifold;
- The Spoon.

For now, **The Spoon Project** is intentionally broad enough to survive being wrong about the anatomy.

---

## Repository shape

```text
the-spoon-project/
├── README.md
├── prompts/
│   ├── minimal_pairs.jsonl
│   ├── adversarial_controls.jsonl
│   ├── literary_passages.jsonl
│   └── multilingual_pairs.jsonl
├── notebooks/
│   ├── 01_activation_capture.ipynb
│   ├── 02_layerwise_probes.ipynb
│   ├── 03_activation_patching.ipynb
│   ├── 04_feedback_path.ipynb
│   ├── 05_persistence.ipynb
│   └── 06_training_checkpoints.ipynb
├── src/
│   ├── models.py
│   ├── prompts.py
│   ├── activation_store.py
│   ├── probes.py
│   ├── patching.py
│   ├── interventions.py
│   └── metrics.py
├── results/
│   ├── figures/
│   ├── causal_maps/
│   └── negative_results/
└── docs/
    ├── hypothesis.md
    ├── experimental_protocol.md
    ├── reading-list.md
    └── glossary.md
```

---

## Near-term deliverables

- A small, adversarial prompt dataset separating arousal from interpretation;
- a reproducible activation-capture notebook;
- layer-by-layer maps of threat, arousal, bodily state, and appraisal;
- a causal patching experiment testing bodily feedback;
- a persistence analysis across later tokens;
- a training-checkpoint analysis;
- a short report documenting both successful and failed interventions.

---

## Open questions

- Does the model represent a body state even when no bodily words appear?
- Does arousal exist as a general latent variable, separate from fear or excitement?
- Can a body-state intervention change the interpretation of an ambiguous event?
- Is the effect persistent, or recomputed from the visible context each time?
- Does the model maintain one integrated appraisal or several competing appraisals?
- Are there distinct fast and slow states resembling adrenaline and cortisol timescales?
- Does the same mechanism affect literature, moral judgment, planning, and safety decisions?
- Does agentic memory turn a temporary simulated state into something closer to homeostasis?
- Is the virtual body merely a narrative model of humans, or can it become a regulatory model of the artificial agent itself?
- What survives when we change the language, architecture, model size, and interpretability method?

---

## Why this may matter

If the loop exists, it would help explain how a model moves from words to something more like an actionable situation model.

It might also illuminate:

- emotional forecasting;
- narrative coherence;
- ambiguity resolution;
- moral intuition;
- risk sensitivity;
- confidence and unease;
- persistent agent states;
- manipulation through emotionally loaded context;
- why some prompts produce behavioral changes that outlast the triggering words.

It may tell us something about artificial systems.

It may also give us another mirror for thinking about ourselves.

---

## Final thought

Humans rarely encounter reality without interpretation. We receive signals, compress them into feelings, and then use those feelings as evidence about the world that produced them.

A language model receives tokens, constructs latent states, and uses those states to forecast the next token.

Perhaps there is no artificial stomach.

Perhaps there is no artificial vagus.

Perhaps there is only a learned loop that turns context into appraisal, appraisal into a virtual body, and the virtual body back into meaning.

> **There is no spoon. Only yourself.**
