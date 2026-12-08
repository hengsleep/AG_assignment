import os
import os,sys,json
from pathlib import Path
from dataclasses import replace
import numpy as np,torch
BASE=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(BASE/'work/hf_cache')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)
from magni_il.config import DatasetConfig
from magni_il.dataset.episodes import load_episode_table,open_dataset,env_config_for_dataset
from magni_il.dataset.splits import load_splits,check_no_leakage,LeakageError
from magni_il.dataset.loaders import make_dataloaders,NavChunkDataset
from magni_il.dataset.normalization import compute_stats,Preprocessor
ROOT=Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(BASE/'data/team_human_ready_257' if (BASE/'data/team_human_ready_257').exists() else BASE/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(BASE/'data/team_human_ready_257' if (BASE/'data/team_human_ready_257').exists() else BASE/'data/magni_demos')))).exists() else BASE/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(BASE/'data/team_human_ready_257' if (BASE/'data/team_human_ready_257').exists() else BASE/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(BASE/'data/team_human_ready_257' if (BASE/'data/team_human_ready_257').exists() else BASE/'data/magni_demos')))).exists() else BASE/'data/magni_demos')))).exists() else BASE/'data/magni_demos')));OUT=BASE/'outputs/task2_current_checks';OUT.mkdir(parents=True,exist_ok=True)
cfg=replace(DatasetConfig.from_yaml(),batch_size=4,num_workers=0)
splits=load_splits(ROOT/'splits.json');episodes=load_episode_table(ROOT)
check_no_leakage(splits,episodes,('train','train_multi'))
bad={'train':splits['train'],'val':splits['val']+[splits['train'][0]]}
try:check_no_leakage(bad,episodes,('train','train_multi'));raise AssertionError('leak not rejected')
except LeakageError:pass
raw=open_dataset(ROOT,video_backend='pyav')
stats=compute_stats(raw,splits['train'])
cols=raw.hf_dataset.select_columns(['episode_index','action','observation.state','observation.lidar']).with_format('numpy')[:]
mask=np.isin(np.asarray(cols['episode_index']).reshape(-1),splits['train'])
for key in ('action','observation.state','observation.lidar'):
 x=np.asarray(cols[key],dtype=np.float64)[mask]
 np.testing.assert_allclose(stats[key]['mean'],x.mean(0));np.testing.assert_allclose(stats[key]['std'],x.std(0))
checks=['layout isolation and leakage rejection','training-only statistics match independent NumPy computation']
for fmt in ('act','vla'):
 train,val,pre=make_dataloaders(ROOT,cfg,splits,fmt=fmt)
 batch=next(iter(train));assert batch['action_is_pad'].shape==(4,20)
 for v in batch.values():
  if isinstance(v,torch.Tensor):assert torch.isfinite(v).all()
 assert val is not None and val.dataset.augmenter is None
 a=val.dataset[0];b=val.dataset[0]
 for k in a:
  if isinstance(a[k],torch.Tensor):torch.testing.assert_close(a[k],b[k])
 episode=splits['val'][0];single=NavChunkDataset(ROOT,[episode],pre,20,fmt=fmt)
 last=single[len(single)-1];pad=last['action_is_pad']
 assert not pad[0] and pad[1:].all()
 actions=last['actions' if fmt=='act' else 'action'];torch.testing.assert_close(actions,actions[0].expand_as(actions))
 if fmt=='vla':
  record=single.dataset[len(single)-1];torch.testing.assert_close(last['observation.state'],record['observation.state'])
  torch.testing.assert_close(actions,record['action']);assert last['observation.images.front'].min()>=0 and last['observation.images.front'].max()<=1
 pre.save(OUT/f'preprocessor_{fmt}.json');restored=Preprocessor.load(OUT/f'preprocessor_{fmt}.json')
 x=torch.tensor([[.1,.2]])
 torch.testing.assert_close(pre.action.normalize(x),restored.action.normalize(x))
 torch.testing.assert_close(x,pre.action.denormalize(pre.action.normalize(x)),atol=1e-6,rtol=1e-5)
 checks.append(f'{fmt}: real batching, deterministic validation, episode-end padding, preprocessing save/load')
# Also exercise the alternate training-only mean/std path.
normalized=replace(cfg,action_normalization='mean_std',state_normalization='mean_std')
train,val,pre=make_dataloaders(ROOT,normalized,splits)
assert torch.isfinite(next(iter(train))['actions']).all()
checks.append('mean_std normalization loader runs using training-only statistics')
(OUT/'training_stats.json').write_text(json.dumps(stats,indent=2))
(OUT/'checks.json').write_text(json.dumps({'passed':checks,'episodes':len(episodes)},indent=2))
print('\n'.join('PASS '+c for c in checks),flush=True)
