# ChurnGuard · [your specific contribution]

Replace the brackets with your own evidence. Keep the starter guide as GUIDE.md and write a short README for reviewers.

## Who needs it?

[Who uses this? What can they know on day 0? What happens to a flagged account? What should the score never decide?]

## Try the demo

[Show a screenshot. Give the exact environment, setup, training, testing and Streamlit commands. Include a valid sample and one rejected input.]

## Experiment record

- Dataset, seed, split, versions, code revision and omitted fields · [...]
- Derived feature and expected effect · [...]
- Rule agreed before test evaluation · [...]
- Three-fold training choices · [...]

| Validation model | Threshold | Flagged | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority | | | | | |
| Logistic | | | | | |
| Tree | | | | | |

**Locked test** · [Report confusion counts and metrics for the selected model only. Describe one false alarm and one miss. Link your reviewed model card and explain a limitation.]

## My contribution

The NED AI bootcamp starter supplied fictional data, the training harness, an initial dashboard and scoring utilities. I implemented [your actual work]. I changed [decision] because [evidence]. My test checks [failure case]. Given another week I would [next experiment].

## Two-minute demo

1. First 20 seconds · Show how a high-accuracy rule can miss every cancellation.
2. Next 40 seconds · Compare two thresholds and explain the team's capacity.
3. Next 30 seconds · Show your original feature and score a new account. Reject the broken CSV.
4. Last 30 seconds · Show a held-out error. Explain one monitoring check and a use you would decline.

## Publishing checklist

- Run from a clean checkout. Share the code, synthetic CSV files, tests, screenshot, verified results and reviewed model card. Copy selected reports out of the ignored artifacts folder into a reports folder.
- Exclude local environments, uploaded data, credentials and Joblib binaries. Review the staged files before publishing.
- Use your own measured numbers. A sample résumé bullet after completing the work could read “Compared [models] on 10,000 synthetic telecom accounts, selected a review threshold under [constraint] and achieved [held-out recall] at [precision]. Built [personal contribution] and tested [failure case].”
- Do not claim customers retained or revenue saved. No intervention was measured.
