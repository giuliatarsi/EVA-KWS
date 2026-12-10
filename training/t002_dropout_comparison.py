"""T002 dropout 0.50 versus the completed reference campaign (0.25). Run with F5."""
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def main():
    import csv, json
    from dataclasses import replace
    from training.config import Settings, MFCCConfig, ModelConfig, write_json
    from training.cross_validation import run_cross_validation, make_folds
    from training.data import index_dataset
    campaign=PROJECT/'results/v3_fft512_campaign/93a18290e8cbe01a'
    rows=list(csv.DictReader((campaign/'campaign_summary.csv').open()))
    baseline=next(x for x in rows if x['binary']=='False' and x['phase']=='architecture'
                  and x['family']=='cnn1d' and x['filters']=='8-16-32'
                  and x['kernel']=='5' and x['n_mfcc']=='13' and x['n_mels']=='40')
    old=json.loads((campaign/'protocol.json').read_text())['settings']
    settings=Settings(**{**old,'data_dir':PROJECT/'data_v3',
                         'cache_dir':PROJECT/'cache',
                         'output_dir':PROJECT/'results/t002_dropout_comparison',
                         'binary':False,'show_plots':False,'save_plots':True,
                         'seeds':tuple(old['seeds'])})
    settings.output_dir.mkdir(parents=True,exist_ok=True)
    # Verify the complete train/validation/test membership against the old campaign.
    records=index_dataset(settings.data_dir,False)
    folds,_=make_folds(records,settings.n_folds,settings.split_seed,settings.validation_fraction)
    ref_splits=Path(baseline['summary_folder']).parent/'splits'
    for i,fold in enumerate(folds,1):
        original=list(csv.DictReader((ref_splits/f'fold_{i:02}_manifest.csv').open()))
        expected={x['relative']:(x['subset'],x['group'],x['original_label']) for x in original}
        actual={x['relative']:(x['subset'],x['group'],x['original_label']) for x in fold}
        if actual!=expected:
            raise ValueError(f'Fold {i} differs from the original campaign; comparison stopped')
    write_json(settings.output_dir/'protocol.json',dict(candidate='T002',
               reference=baseline,dropout_values=[.25,.50],identical_fold_membership=True))
    print('T002: identical five folds verified; dropout 0.50; all other settings unchanged.',flush=True)
    result=run_cross_validation(settings,[MFCCConfig(n_mfcc=13,n_mels=40,n_fft=512)],
             [ModelConfig(family='cnn1d',filters=(8,16,32),kernel=5,dropout=.50)],
             display_plots=False,save_plots=True)[0]
    metrics=['test_accuracy_mean','test_eva_precision_mean','test_eva_recall_mean',
             'test_eva_f1_mean','test_eva_f1_std','test_eva_auc_roc_mean']
    comparison={key:{'dropout025':float(baseline[key]),'dropout050':float(result[key]),
                     'difference':float(result[key])-float(baseline[key])} for key in metrics}
    write_json(settings.output_dir/'comparison.json',dict(reference=baseline,
               dropout050=result,metrics=comparison,finished=True))
    print(json.dumps(comparison,indent=2),flush=True)
    return comparison


if __name__=='__main__':
    results=main()
