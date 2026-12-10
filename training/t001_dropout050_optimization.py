"""Controlled T001 dropout0.50 batch and learning-rate follow-up; F5 in Spyder."""
from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:sys.path.insert(0,str(PROJECT))

def main():
 import csv,json
 from dataclasses import replace
 from training.config import Settings,MFCCConfig,ModelConfig,write_json
 from training.cross_validation import run_cross_validation,make_folds
 from training.data import index_dataset
 from training.campaigns import _write_csv
 campaign=PROJECT/'results/v3_fft512_campaign/93a18290e8cbe01a'
 rows=list(csv.DictReader((campaign/'campaign_summary.csv').open()))
 reference=next(x for x in rows if x['binary']=='False' and x['campaign_name']=='ablation_dropout050')
 old=json.loads((campaign/'protocol.json').read_text())['settings']
 base=PROJECT/'results/t001_dropout050_optimization'
 settings=Settings(**{**old,'data_dir':PROJECT/'data_v3','cache_dir':PROJECT/'cache','output_dir':base,'binary':False,'show_plots':False,'save_plots':True,'seeds':tuple(old['seeds'])})
 feature=MFCCConfig(n_mfcc=13,n_mels=40,n_fft=512)
 model=ModelConfig(family='cnn1d',filters=(8,16,32),kernel=7,dropout=.50)
 assert settings.gaussian_std==.45 and settings.time_mask_max_frames==1
 assert settings.batch_size==128 and settings.learning_rate==.005
 records=index_dataset(settings.data_dir,False)
 folds,_=make_folds(records,settings.n_folds,settings.split_seed,settings.validation_fraction)
 ref_splits=Path(reference['summary_folder']).parent/'splits'
 for i,fold in enumerate(folds,1):
  original=list(csv.DictReader((ref_splits/f'fold_{i:02}_manifest.csv').open()))
  expected={x['relative']:(x['subset'],x['group'],x['original_label']) for x in original}
  actual={x['relative']:(x['subset'],x['group'],x['original_label']) for x in fold}
  if actual!=expected:raise ValueError(f'Fold {i} differs from original campaign')
 cases=[('batch64',64,.005),('batch256',256,.005),('lr0001',128,.001),('lr001',128,.01)]
 base.mkdir(parents=True,exist_ok=True)
 write_json(base/'protocol.json',dict(candidate='T001',dropout=.50,reference=reference,settings=settings,feature=feature,model=model,identical_fold_membership=True,cases=cases,strategy='one parameter at a time; reference reused'))
 summary=[dict(reference,case_name='reference_batch128_lr0005')]
 print('T001 dropout0.50: four cases x five identical verified folds = 20 trainings.',flush=True)
 print(f'OUTPUT: {base}',flush=True)
 for name,batch,rate in cases:
  print(f'CASE {name}: batch={batch}, LR={rate}',flush=True)
  local=replace(settings,batch_size=batch,learning_rate=rate,output_dir=base/name)
  result=run_cross_validation(local,[feature],[model],display_plots=False,save_plots=True)[0]
  summary.append(dict(result,case_name=name));_write_csv(base/'summary.csv',summary)
  write_json(base/'status.json',dict(planned=4,completed=len(summary)-1,finished=False))
 winner=max(summary,key=lambda x:float(x['test_eva_f1_mean']))
 write_json(base/'comparison.json',dict(reference=reference,cases=summary,winner=winner,criterion='mean outer-fold EVA F1, development comparison',finished=True))
 write_json(base/'status.json',dict(planned=4,completed=4,finished=True))
 for row in summary:print(row['case_name'], 'F1=',row['test_eva_f1_mean'],'precision=',row['test_eva_precision_mean'],'recall=',row['test_eva_recall_mean'],flush=True)
 return summary

if __name__=='__main__':results=main()
