"""Controlled T003 ablations and batch comparison on the V3/FFT512 dataset."""
from dataclasses import replace
from pathlib import Path
from training.config import MFCCConfig, ModelConfig, plain, digest, write_json
from training.campaigns import CampaignCase, _write_csv, plan_rows


def build_cases():
    feature = MFCCConfig(n_mfcc=20, n_mels=40, n_fft=512)
    reference = CampaignCase('reference', ('regularization', 'batch'), feature,
                            ModelConfig(family='cnn1d', filters=(8,16,32), kernel=3, dropout=.25),
                            batch_size=128)
    return [reference,
            replace(reference, name='no_augmentation', phases=('regularization',),
                    gaussian_std=0., time_mask_max_frames=0),
            replace(reference, name='no_dropout', phases=('regularization',),
                    model=replace(reference.model, dropout=0.)),
            replace(reference, name='neither', phases=('regularization',),
                    model=replace(reference.model, dropout=0.), gaussian_std=0., time_mask_max_frames=0),
            replace(reference, name='batch64', phases=('batch',), batch_size=64),
            replace(reference, name='batch256', phases=('batch',), batch_size=256)]


def run_t003_followup(settings):
    from training.cross_validation import run_cross_validation
    from training.data import index_dataset, fingerprint
    if not settings.cross_validation:
        raise ValueError('T003 follow-up requires grouped cross-validation')
    settings = replace(settings, binary=False, epochs=100, seeds=(42,),
                       split_seed=42, n_folds=5, learning_rate=.005,
                       class_weight_mode='none', early_stopping=False,
                       show_plots=False, save_plots=True)
    cases=build_cases()
    protocol=dict(candidate='T003', settings=plain(settings),
                  dataset=fingerprint(index_dataset(settings.data_dir,False)),
                  cases=[c.signature() for c in cases])
    base=Path(settings.output_dir)/'t003_followup'/digest(protocol)[:16]
    base.mkdir(parents=True, exist_ok=True)
    write_json(base/'protocol.json',protocol)
    _write_csv(base/'plan.csv',plan_rows(cases))
    print(f'T003: 6 configurations x 5 folds = 30 trainings; output: {base}',flush=True)
    print('100 epochs; checkpoint=min validation loss; train/validation loss and accuracy saved.',flush=True)
    summary=[]
    for case in cases:
        local=replace(settings, **case.training_overrides(), output_dir=base/case.name)
        print(f'CASE: {case.name}',flush=True)
        rows=run_cross_validation(local,[case.feature],[case.model],
                                  display_plots=False,save_plots=True)
        summary.extend(dict(row,case_name=case.name,gaussian_std=case.gaussian_std,
                            time_mask_max_frames=case.time_mask_max_frames) for row in rows)
        _write_csv(base/'summary.csv',summary)
        write_json(base/'status.json',dict(completed=len(summary),planned=len(cases),finished=False))
    write_json(base/'status.json',dict(completed=len(summary),planned=len(cases),finished=True))
    print(f'T003 follow-up complete: {base}',flush=True)
    return summary
