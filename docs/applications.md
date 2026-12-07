# Applications

## What makes a good fit

Four properties decide whether gradchain will work on a problem:

1. **One number.** The goal reduces to a single KPI.
2. **Cheap, repeatable measurement.** Every step needs a fresh measurement, so the KPI has to be affordable to measure many times.
3. **Text levers.** The things you want to change are instructions an LLM can edit.
4. **Natural stages.** The work splits into steps such as research, plan and write, which gives the chain its depth.

The second property usually decides the matter.

```mermaid
flowchart TD
    Q1{Does the goal reduce<br/>to one number?} -- no --> N1[Define a KPI first]
    Q1 -- yes --> Q2{Can you measure it in<br/>minutes, at low cost?}
    Q2 -- yes --> G["Good fit: many small steps"]
    Q2 -- no --> Q3{Can a simulation or a<br/>proxy stand in for it?}
    Q3 -- yes --> P["Two phases: tune on the proxy,<br/>then take a few large live steps"]
    Q3 -- no --> S["Poor fit: each step takes too long"]
```

## Applications by fit

| Application | Chain | KPI | Measurement | Fit |
|---|---|---|---|---|
| Classification and routing | triage → label | accuracy on labeled data | seconds, exact | excellent |
| Agent and prompt pipelines | retrieve → reason → answer | eval-set score | minutes | excellent |
| Writing to a specification | outline → draft | readability, coverage, length | instant, exact | excellent testbed |
| Code performance | plan → implement → tune | benchmark runtime, tests passing | seconds | excellent, needs a sandbox |
| Ads | strategy → messaging → copy | click-through rate, cost per acquisition | hours to days, noisy | good, with budget or a proxy |
| Cold outreach | research → angle → email | reply rate | days, small samples | good |
| Lifecycle messages (onboarding, reminders, renewals) | segment → message → timing | action rate | hours, high volume | good |
| Landing and pricing pages | positioning → structure → copy | conversion, revenue per visitor | days, noisy | fair |
| Search-engine content | research → outline → article | ranking, organic traffic | weeks | poor |

The [example notebooks](../examples) cover writing to a specification, classification, ads scored by a simulated audience, and ads measured on noisy live traffic.

## A marketing chain in depth

```mermaid
flowchart LR
    B[Brief] --> S[strategist]
    S --> M[messaging]
    M --> C[copywriter]
    C --> H[channel]
    H --> K{{"KPI: click-through rate"}}
    K -. feedback .-> H
    H -. input gradient .-> C
    C -. input gradient .-> M
    M -. input gradient .-> S
```

| Layer | Agent | Instructions it can edit | Output |
|---|---|---|---|
| 1 | strategist | target segment, positioning, value proposition | strategy brief |
| 2 | messaging | angle, offer, proof points | message brief |
| 3 | copywriter | hook, tone, structure | ad copy |
| 4 | channel (live campaigns only) | audiences, budget split, timing | running campaign |

### Reading the backward pass

When the KPI comes back low, the critique moves up the chain:

- **channel:** "Delivery was fine. The audience saw the ad and did not click."
- **copywriter:** "The hook leads with features. The variants that worked opened with a problem."
- **messaging:** "The time-saving angle keeps losing. This audience reacts to cost and certainty."
- **strategist:** "Cost-sensitive freelancers may be a different segment from the one in the brief."

### What depth means

Depth sets how far up the stack the system may question its assumptions. With one agent it tunes copy inside a fixed message. With four it can conclude that the segment is wrong. Deeper chains allow larger moves, at the price of noisier credit assignment.

### Noise sets the step size

Live marketing KPIs are noisy. Detecting a 10% relative lift on a 2% click-through rate (2.0% to 2.2%) at the usual A/B test thresholds (5% significance, 80% power) takes about 80,000 impressions per variant. A 50% lift needs under 4,000. Each step is a small experiment, so:

- **Take few, large steps.** Use a high `lr` so each change is bold enough to show up above the noise.
- **Optimize higher in the funnel.** Clicks need far less traffic per step than purchases.
- **Measure more than once.** With `repeats=3` a step is kept only when its gain passes a significance test, so a lucky flight cannot carry a weak ad forward.
- **Cap the spend and save the run.** `steps` bounds the number of flights, `max_calls` bounds the model calls, and `checkpoint` lets a run that lasts days survive a restart.

### Two phases

```mermaid
flowchart LR
    subgraph sim ["Phase 1: simulated"]
        A[Persona panel scores the ads] --> B[Many small steps, minutes each]
    end
    subgraph live ["Phase 2: live"]
        C[Ad platform measures clicks] --> D[Few large steps, days each]
    end
    sim -- best chain --> live
```

Phase 1 is free and fast, which makes it good for finding a strong starting chain. It can be gamed, so treat its gains as provisional until phase 2 confirms them on live traffic. The [marketing notebook](../examples/03_marketing_campaign.ipynb) implements phase 1 and computes the traffic phase 2 needs. The [live traffic notebook](../examples/04_live_traffic.ipynb) runs phase 2 against a simulated ad platform, with repeated flights, a significance test, a call budget and a checkpoint.

## Related work

gradchain combines ideas from several lines of research. The [benchmark](benchmark.md) runs it next to two of these systems on the same tasks.

**Optimizing prompts with text feedback**

- **OPRO** ([Yang et al., 2023](https://arxiv.org/abs/2309.03409)): a model reads past solutions with their scores and proposes better ones.
- **ProTeGi** ([Pryzant et al., 2023](https://arxiv.org/abs/2305.03495)): prompt optimization with textual gradients and beam search.
- **TextGrad** ([Yuksekgonul et al., 2024](https://arxiv.org/abs/2406.07496)): automatic differentiation where the gradients are text.
- **Trace** ([Cheng et al., 2024](https://arxiv.org/abs/2406.16218)): optimizes the prompts and code of a workflow from its execution trace.
- **LLM-AutoDiff** ([Yin and Wang, 2025](https://arxiv.org/abs/2501.16673)): text gradients for pipelines with many components, including loops. It ships in AdalFlow.

**Searching over candidates**

- **MIPRO** ([Opsahl-Ong et al., 2024](https://arxiv.org/abs/2406.11695)): tunes the instructions and examples of multi-stage programs in DSPy.
- **GEPA** ([Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)): rewrites prompts from feedback and keeps a pool of candidates that each win on some example. gradchain's `select="pareto"` and `screen` follow its candidate pool and its cheap first check.

**Assigning credit in a chain**

- **Textual Equilibrium Propagation** ([Chen et al., 2026](https://arxiv.org/abs/2601.21064)): shows that text gradients get vaguer or longer as chains get deeper, and replaces the backward pass with a critic per agent. gradchain keeps the backward pass and adds skip connections, which addresses part of the problem.
- **AgentGrad** ([Chu et al., 2026](https://arxiv.org/abs/2609.08572)): finds the agent responsible for a failure by changing one agent at a time. gradchain's blame order applies the same idea in a cheaper form: when a step on the most blamed agent fails, the next step tries the agent ranked second.

**Changing the structure or the weights**

- **ADAS** ([Hu et al., 2024](https://arxiv.org/abs/2408.08435)), **AFlow** ([Zhang et al., 2024](https://arxiv.org/abs/2410.10762)) and **GPTSwarm** ([Zhuge et al., 2024](https://arxiv.org/abs/2402.16823)) search over how many agents there are and how they connect. gradchain leaves the shape of the chain to you.
- **ART** ([OpenPipe](https://github.com/OpenPipe/ART)) and **Agent Lightning** ([Microsoft](https://github.com/microsoft/agent-lightning)) train model weights with reinforcement learning. gradchain leaves the model as it is and edits the prompts, so it works with any model behind an API.

### Where gradchain fits

Several of these projects are frameworks that your pipeline has to be written in, and most assume a score that is cheap and exact. gradchain is aimed at a different corner:

- **Small.** Nine modules with no required dependencies. It wraps the pipeline you have.
- **Built for KPIs that cost money and move by chance.** A step size and a noise tolerance, repeated measurements with a significance test, a cap on model calls, and runs that resume after a restart.
- **Checks itself.** Calibration compares the gains the critic predicted with the gains that were measured.
