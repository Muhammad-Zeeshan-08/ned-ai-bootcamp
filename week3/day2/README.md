# Sunday · Would the result hold up on different examples?

Open [Day 2 in the playground](../../playground/ml/index.html#features). Start with Saturday’s conclusion that depth 2 worked best on eight validation cases. What if we happened to choose eight easy ones?

## Short classroom route

1. **Change the units.** Use [Distance](../../playground/ml/index.html#features-4). Ask why changing rupees to thousands changes the nearest customer. Compare [both scaling methods](../../playground/ml/index.html#features-7).
2. **Group six shoppers.** In [Move](../../playground/ml/index.html#clustering-5), alternate moving centres and reassigning shoppers. Check how [scaling](../../playground/ml/index.html#clustering-6) changes the groups. Here we have no target labels.
3. **Return to price prediction.** In [Split](../../playground/ml/index.html#tuning), compare the first and last groups. Rotate through [the folds](../../playground/ml/index.html#tuning-2), then [run the grid](../../playground/ml/index.html#tuning-5). Ask which rows are still available for an independent test. Finish by tracing [one new home](../../playground/ml/index.html#pipelines-6) through the fitted pipeline.
4. **Restart Python.** [Save and reload](../../playground/ml/index.html#inference-3) the same pipeline. Try a [broken request](../../playground/ml/index.html#inference-6) and ask whether the model saw it.
5. **Check the result.** Change the [group mix](../../playground/ml/index.html#inspection-3), then [diagnose a drift alert](../../playground/ml/index.html#inspection-6). Ask what students can report before actual prices arrive.

**Class 3 hand-in** · Try [selecting clues](../../playground/ml/index.html#features-9) and [sampling two settings](../../playground/ml/index.html#tuning-6). Record one feature hypothesis and one tuning hypothesis, the split and seed, both validation scores and what you would keep.

**Class 4 hand-in** · Bring the saved price pipeline, an example of reloading it, the model card and your ChurnGuard baseline with a metric choice.

Leave time for the TA project. Students can take one of these experiments further using the chapter labs.

## Practice builds

- [07 · FeatureLab](07_feature_engineering/README.md) prepares numeric and categorical clues.
- [08 · ShopperIQ](08_kmeans/README.md) explores customer segments without an answer column.
- [09 · Model Tuner](09_model_tuning/README.md) compares hyperparameters using the same folds and checks a refitted model once.
- [10 · Pipeline Studio](10_pipelines/README.md) joins numeric and categorical inputs and predicts prices for a new CSV batch.
- [11 · PricePoint](11_model_inference/README.md) serves a saved pipeline through FastAPI and checks each listing before predicting.
- [12 · Model Inspector](12_model_inspector/README.md) checks errors on new homes and exports a model card.

## TA project · ChurnGuard

[Start the guided project](13_churnguard_starter/README.md) · [Read the brief and rubric](CLASS-5-PROJECT-BRIEF.md). Folder 13 is the integration project after the twelve lessons.

[Saturday recap](../day1/README.md) · [Setup and full chapter list](../README.md)
