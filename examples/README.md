# Examples

| Notebook | What it shows | KPI |
|---|---|---|
| [01_readability](01_readability.ipynb) | The full loop on a KPI that is free and exact: a planner and a writer tuned toward plain English | Flesch reading ease and keyword coverage |
| [02_support_ticket_routing](02_support_ticket_routing.ipynb) | Tuning a pipeline against labeled data, with a hold-out set and a diff of what the critic changed | Routing accuracy |
| [03_marketing_campaign](03_marketing_campaign.ipynb) | A three-agent marketing chain scored by a simulated audience, noise and `tolerance`, and the traffic a live test needs | Simulated click probability |
| [04_live_traffic](04_live_traffic.ipynb) | A campaign measured in noisy clicks: repeated measurements with a significance test, a cap on model calls, and a run that resumes after a restart | Click-through rate on a simulated ad platform |

Start with the first notebook. It is the cheapest to run and shows every part of the loop.

## Running them

```bash
pip install "gradchain[anthropic]" jupyterlab
export ANTHROPIC_API_KEY=...
jupyter lab
```

Every notebook calls the Claude API, so each run costs money. The notebooks use `claude-haiku-5-5` for the agents and `claude-opus-5-5` for the critic, and cap runs at eight steps or fewer. Lower `steps` for a first try.

The Mermaid diagrams render in JupyterLab 4.1 or later. The same diagrams, with longer explanations, are in the [docs](../docs).

## How they are tested

`tests/test_examples.py` runs every notebook offline, with a scripted model in place of Claude, so the examples stay in sync with the library. Notebooks are committed without outputs.
