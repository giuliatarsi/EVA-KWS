# Training

Run commands from the repository root in an environment matching `requirements.txt`. Restore `data_v3/` from the experimental archive first; [dataset format](../docs/dataset.md).

```sh
python -m training.train                    # Selected T001: grouped five-fold CV
python -m training.train_final_three_class  # Final T001 fit + float32/int8 export
```

Spyder users can open these files and run F5. Check configuration before running: these commands train models.

## Experiments

- `train.py`: defaults to the final T001 configuration. To repeat the full campaign set `MODE='custom_grid'`, `GRID_SCOPE='overnight_v3'`: 96 architecture/MFCC cases per task, binary and three-class, followed by winner regularisation variants.
- `overnight_campaign.py`: complete V3 campaign scheduler.
- `t001_dropout050_optimization.py`: batch-size/learning-rate follow-up.
- `t002_dropout_comparison.py`, `t003_followup.py`: additional candidate comparisons. Some follow-ups read the original V3 campaign outputs; restore them with the archive recovery utility before running.
- `train_final.py`: alternative binary B003 export; not the final paper model.

V3 contains 1701 segments. All recordings from a speaker/environment remain grouped. Five outer folds support model comparison; internal validation selects the lowest-validation-loss checkpoint over 100 epochs. Fold results used for model selection and final-export validation are not independent final-test estimates.

Paths resolve from the repository root. Outputs go to `results/`, MFCC caches to `cache/`; neither is normally committed. [Deployment](../deployment/README.md) · [Experimental archive](../EVA_experimental_data_v1.zip).
