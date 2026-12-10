"""V3: confronto completo binario/tre classi e ablation sui vincitori."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import json
from training.config import MFCCConfig, ModelConfig, plain
from training.campaigns import CampaignCase, _preflight, _write_csv, _save_json, plan_rows, _paired_comparison


def architecture_cases():
    return [CampaignCase(
        f"{family}_f{'-'.join(map(str, filters))}_k{k}_mfcc{c}_mel{m}",
        ('architecture_grid',), MFCCConfig(n_mfcc=c, n_mels=m, n_fft=512),
        ModelConfig(family=family, filters=filters, kernel=k, dropout=.25),
        batch_size=128)
        for (c,m), family, filters, k in product(
            [(13,32),(20,32),(13,40),(20,40)], ['cnn1d','cnn2d'],
            [(4,8),(8,16),(16,32),(8,16,32)], [3,5,7])]


def regularization_cases(winner):
    policies = [('no_augmentation',.25,0.,0), ('no_dropout',0.,.45,1),
                ('neither',0.,0.,0), ('dropout010',.10,.45,1),
                ('dropout050',.50,.45,1)]
    return [replace(winner, name='ablation_'+name, phases=('regularization',),
                    model=replace(winner.model,dropout=dropout),
                    gaussian_std=std,time_mask_max_frames=mask)
            for name,dropout,std,mask in policies]



def optimization_cases(winner):
    """Un parametro alla volta; il riferimento è già nella grid principale."""
    return [
        replace(winner, name=f'batch_{batch}', phases=('optimization',),
                batch_size=batch)
        for batch in (64, 256)
    ] + [
        replace(winner, name=f'lr_{rate:g}', phases=('optimization',),
                learning_rate=rate)
        for rate in (.001, .01)
    ]


def run_overnight_campaign(settings):
    from training.cross_validation import run_cross_validation
    from training.data import index_dataset, fingerprint
    if not settings.cross_validation:
        raise ValueError('La campagna richiede cross_validation=True')
    records=index_dataset(settings.data_dir)
    # Usa la stessa validazione del training: le differenze entro la
    # tolleranza sono uniformate solo in memoria, senza modificare i WAV.
    from training.features import read_clip
    audio_config = MFCCConfig(n_fft=512)
    bad = []
    for record in records:
        try:
            read_clip(record, audio_config, settings.length_tolerance_ms)
        except (ValueError, EOFError) as exc:
            bad.append(str(exc))
    if bad:
        raise ValueError(f'Audio non conformi: {bad}')
    cases=architecture_cases()
    protocol=dict(dataset=fingerprint(records),settings=plain(settings),
                  cases=[c.signature() for c in cases],version=1)
    from training.config import digest
    base=Path(settings.output_dir)/'v3_fft512_campaign'/digest(protocol)[:16]
    base.mkdir(parents=True,exist_ok=True)
    _save_json(base/'protocol.json',protocol)
    # Separato dal protocollo delle architetture: conserva il riuso dei fold
    # già completati quando vengono aggiunte prove sul vincitore.
    planned = 2 * (len(cases) + 5 + 4)
    _save_json(base/'winner_followup_protocol.json', dict(
        batch_sizes=[64, 128, 256], learning_rates=[.001, .005, .01],
        strategy='one parameter at a time relative to architecture winner',
        reference_already_in_architecture_grid=True, planned=planned))
    _write_csv(base/'architecture_plan.csv',plan_rows(cases))
    _preflight(settings,base)
    print(f'OUTPUT: {base}',flush=True)
    print(f'{planned} configurazioni: 192 architetture + 10 ablation + 8 prove batch/LR; '
          f'{planned * settings.n_folds * len(settings.seeds)} training.', flush=True)
    print('Selezione: massimo F1 EVA medio; parità risolta con meno parametri, poi nome.',flush=True)
    summary=[]; failures=[]; task_rows={}; winners={}

    def run_case(case,binary,phase):
        task='binary' if binary else 'three_class'
        local=replace(settings,**case.training_overrides(),binary=binary,
                      output_dir=base/task/phase/f'{case.name}_{case.key}',
                      show_plots=False,save_plots=False)
        print(f'\n{task} / {phase} / {case.name}',flush=True)
        try:
            rows=run_cross_validation(local,[case.feature],[case.model],
                                      display_plots=False,save_plots=False)
            row=dict(rows[0],case_id=case.key,campaign_name=case.name,
                     binary=binary,phase=phase,gaussian_std=case.gaussian_std,
                     time_mask_max_frames=case.time_mask_max_frames)
            summary.append(row)
            _write_csv(base/'campaign_summary.csv',summary)
            _save_json(base/'campaign_status.json',dict(completed=len(summary),
                        planned=planned,failures=failures))
            return row
        except Exception as exc:
            failures.append(dict(task=task,phase=phase,name=case.name,error=repr(exc)))
            _save_json(base/'failed_experiments.json',failures)
            print('ERRORE: '+repr(exc),flush=True)
            return None

    # Entrambi i task completano la grid prima della scelta delle ablation.
    for binary in (True,False):
        rows={}
        for case in cases:
            row=run_case(case,binary,'architecture')
            if row is not None: rows[case.key]=row
        task_rows[binary]=rows
        if not rows: raise RuntimeError('Nessuna configurazione completata')
        winner=min(rows.values(),key=lambda r:(-r['test_eva_f1_mean'],
                                              r['parameters'],r['campaign_name']))
        winners[binary]=next(c for c in cases if c.key==winner['case_id'])
        _save_json(base/('winner_binary.json' if binary else 'winner_three_class.json'),
                   dict(criterion='maximum mean fold EVA F1',
                        selection_is_development=True,completed_grid=len(rows),
                        planned_grid=len(cases),metrics=winner,
                        signature=winners[binary].signature()))

    comparisons=[]
    for key in task_rows[True].keys() & task_rows[False].keys():
        binary=task_rows[True][key]; three=task_rows[False][key]
        ref=dict(source_folder=binary['summary_folder'],
                 source_summary=str(Path(binary['summary_folder'])/'cv_summary.json'),metrics=binary)
        try:
            comparisons.append(_paired_comparison(dict(three,phases='architecture_grid'),ref,settings))
        except Exception as exc:
            failures.append(dict(case_id=key,comparison_error=repr(exc)))
    _write_csv(base/'binary_vs_three_class.csv',comparisons)
    for binary in (True,False):
        ablations=regularization_cases(winners[binary])
        _write_csv(base/('ablation_binary_plan.csv' if binary else 'ablation_three_class_plan.csv'),
                   plan_rows(ablations))
        for case in ablations: run_case(case,binary,'regularization')
        optimization = optimization_cases(winners[binary])
        _write_csv(base/('optimization_binary_plan.csv' if binary else 'optimization_three_class_plan.csv'),
                   plan_rows(optimization))
        for case in optimization: run_case(case,binary,'optimization')
    _save_json(base/'campaign_status.json',dict(planned=planned,completed=len(summary),
               failures=failures,paired_comparisons=len(comparisons),finished=True))
    print(f'Campagna terminata: {len(summary)}/{planned} configurazioni. Output: {base}',flush=True)
    return summary
