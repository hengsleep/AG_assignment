import os
import sys, json, tempfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
torch.set_num_threads(2)
from magni_il.config import ACTModelConfig, ACTConfig, ACTTrainConfig, DatasetConfig, EnvConfig, VLAInputsConfig
from magni_il.policies.act.model import ACTModel, ACTOutput, act_loss
from magni_il.policies.act.executor import ChunkExecutor
from magni_il.policies.act.train import train_act
from magni_il.policies.act.policy import ACTPolicy
from magni_il.policies.base import PolicyObservation
from magni_il.policies.vla.features import lidar_state, lidar_image, vla_observation
from magni_il.policies.vla.policy import SmolVLAPolicyWrapper
from magni_il.policies.vla.settings import VLASettings
from magni_il.dataset.episodes import load_episode_table, env_config_for_dataset
from magni_il.dataset.splits import split_by_layout, check_no_leakage, save_splits

cfg=ACTModelConfig(d_model=32,nhead=4,enc_layers=1,dec_layers=1,cvae_layers=1,ff_dim=64,latent_dim=8,dropout=0,lidar_channels=(8,16),backbone={'channels':[8,16]})
m=ACTModel(cfg,chunk_size=4,image_size=(32,32),lidar_beams=32).eval()
x=dict(image=torch.randn(2,3,32,32),lidar=torch.randn(2,32),state=torch.randn(2,2))
with torch.no_grad():
 a=m(**x).actions; b=m(**{k:v[:1] for k,v in x.items()}).actions
 torch.testing.assert_close(a[:1],b,atol=1e-6,rtol=1e-5)
 target=torch.randn(2,4,2); pad=torch.tensor([[False,False,True,True],[False,True,True,True]])
 p=m.encode_posterior(x['state'],target,pad)
 target[pad]=float('nan')
 q=m.encode_posterior(x['state'],target,pad)
 for u,v in zip(p,q): torch.testing.assert_close(u,v)
pred=torch.randn(2,4,2,requires_grad=True)
loss=act_loss(ACTOutput(pred,None,None),target,pad,10)['loss']; loss.backward()
assert torch.isfinite(loss) and torch.isfinite(pred.grad).all() and (pred.grad[pad]==0).all()
for mode,n,expected in [('open_loop',4,3),('receding',2,5),('temporal_ensemble',2,10)]:
 e=ChunkExecutor(4,mode,n,m=0)
 def predict(): return np.full((4,2),e.queries,dtype=float)
 values=[e.step(predict)[0] for _ in range(10)]
 assert e.queries==expected
 if mode=='temporal_ensemble': np.testing.assert_allclose(values[:5],[1,1.5,2,2.5,3.5])
 e.reset(); assert e.queries==0 and e.t==0
print('PASS ACT batch independence, posterior padding, loss gradients, executor modes',flush=True)
env=EnvConfig.from_yaml(); ranges=np.full(env.lidar.num_beams,env.lidar.max_range,dtype=np.float32); ranges[0]=np.nan
camera=np.zeros((32,32,3),np.uint8)
for variant in 'ABC':
 inputs=VLAInputsConfig(variant=variant,lidar_image_size=32,lidar_state_size=27)
 values=vla_observation(camera,ranges,np.zeros(2),inputs,env.lidar)
 assert len(values)==(3 if variant=='B' else 2)
 assert all(np.isfinite(v).all() for v in values.values())
 settings=VLASettings(inputs,env.sensor_settings())
 class Fake(torch.nn.Module):
  config=SimpleNamespace(n_action_steps=2,chunk_size=4)
  def reset(self): pass
  def predict_action_chunk(self,batch): return torch.tensor([[[float('nan'),99.],[.1,0],[.2,0],[.3,0]]])
 renders=[]
 obs=PolicyObservation(ranges,np.zeros(2),'go',image_fn=lambda:(renders.append(1) or camera))
 wrapper=SmolVLAPolicyWrapper(Fake(),lambda x:x,lambda x:x,settings)
 wrapper.reset()
 for _ in range(5): assert np.isfinite(wrapper.act(obs)).all()
 assert wrapper.queries==3 and len(renders)==1
 wrapper.reseed(22);wrapper.reset(); r1=torch.randn(3)
 wrapper.reseed(22);wrapper.reset();torch.testing.assert_close(r1,torch.randn(3))
print('PASS VLA A/B/C features, queue, limits and reproducible reset (mock model)',flush=True)
data=Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))
episodes=load_episode_table(data)
splits=split_by_layout(episodes,.15,seed=0)
check_no_leakage(splits,episodes,('train','train_multi'))
out=Path(__file__).resolve().parents[1]/'outputs/task34_current_verification'
out.mkdir(parents=True,exist_ok=True)
save_splits(out/'human_splits.json',splits,{'source':str(data),'synthetic':False})
ds=replace(DatasetConfig.from_yaml(),image_size=(32,32),lidar_beams=None,chunk_size=4,batch_size=4,num_workers=0)
train=replace(ACTTrainConfig(),steps=200,log_every=50,val_every=100,val_batches=2,closed_loop_every=0,checkpoint_every=100,warmup_steps=10)
res=train_act(data,out/'cpu_smoke',ACTConfig(model=cfg,train=train),ds,splits=splits,device='cpu')
policy=ACTPolicy.from_checkpoint(res.best_checkpoint)
env=env_config_for_dataset(data)
obs=PolicyObservation(np.full(env.lidar.num_beams,env.lidar.max_range),np.zeros(2),'go',image_fn=lambda:camera)
assert policy.predict_chunk(obs).shape==(4,2)
from magni_il.utils.plotting import plot_training_history
plot_training_history(res.history,out/'cpu_smoke/training.png')
print('PASS 200-step real-human-data ACT training, validation, checkpoint reload and inference',flush=True)
print('SMOKE ONLY: not a trained final policy and not a success-rate evaluation',flush=True)
