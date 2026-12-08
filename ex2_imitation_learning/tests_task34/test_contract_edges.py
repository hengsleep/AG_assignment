import os
"""Additional contract tests; no GPU and no pretrained weight download."""
import sys, tempfile, shutil, subprocess, ast, json
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));torch.set_num_threads(2)
from magni_il.config import ACTModelConfig,ACTTrainConfig,EnvConfig,VLAInputsConfig
from magni_il.policies.act.model import ACTModel,LidarEncoder,kl_divergence,act_loss,ACTOutput
from magni_il.policies.act.train import make_optimizer,lr_factor,validate,select_episodes
from magni_il.policies.act.executor import ChunkExecutor
from magni_il.policies.act.layers import build_image_backbone
from magni_il.policies.vla.features import lidar_state,lidar_image
from magni_il.policies.vla.settings import write_settings,VLASettings,SETTINGS_FILE
from magni_il.dataset.splits import load_splits
for beams in (1,2,3,7,27):
 for circular in (True,False):
  enc=LidarEncoder(beams,16,(8,16,16),circular)
  assert enc(torch.zeros(2,beams)).shape==(2,enc.num_tokens,16)
torch.testing.assert_close(kl_divergence(torch.zeros(2,3),torch.zeros(2,3)),torch.tensor(0.))
torch.testing.assert_close(kl_divergence(torch.ones(2,3),torch.zeros(2,3)),torch.tensor(1.5))
pred=torch.randn(2,4,2,requires_grad=True);target=torch.full_like(pred,float('nan'))
loss=act_loss(ACTOutput(pred,None,None),target,torch.ones(2,4,dtype=torch.bool),1)['loss'];loss.backward()
assert loss==0 and pred.grad.eq(0).all()
for shape in ((31,35),(96,128)):
 net,c,hw=build_image_backbone({},shape);assert net(torch.zeros(2,3,*shape)).shape==(2,c,*hw)
cfg=ACTModelConfig(d_model=32,nhead=4,enc_layers=1,dec_layers=1,cvae_layers=1,ff_dim=64,latent_dim=8,dropout=0,backbone={'channels':[8,16],'freeze':True})
model=ACTModel(cfg,chunk_size=1,image_size=(32,32),lidar_beams=27)
optim=make_optimizer(model,ACTTrainConfig());assert len(optim.param_groups)==2 and len(optim.param_groups[1]['params'])==0
train=replace(ACTTrainConfig(),warmup_steps=4)
assert [lr_factor(i,train) for i in range(5)]==[.25,.5,.75,1,1]
assert lr_factor(0,replace(train,warmup_steps=0))==1
for kwargs in ({'chunk_size':0},{'chunk_size':4,'mode':'bad'},{'chunk_size':4,'mode':'receding','n_exec':5},{'chunk_size':4,'m':-1}):
 try:ChunkExecutor(**kwargs);raise AssertionError(kwargs)
 except ValueError:pass
ChunkExecutor(1,mode='open_loop',n_exec=-99,m=-99)
executor=ChunkExecutor(2,m=1)
a=executor.step(lambda:np.ones((2,2)))
b=executor.step(lambda:np.ones((2,2))*3)
np.testing.assert_allclose(b,(1+3*np.exp(-1))/(1+np.exp(-1)))
sensor=EnvConfig.from_yaml().lidar
r=np.full(sensor.num_beams,np.nan)
for size in (1,7,30):
 a=lidar_state(r,sensor,size);assert a.shape==(size,) and a.dtype==np.float32 and np.isfinite(a).all()
for size in (1,64):
 a=lidar_image(r,sensor,size);assert a.shape==(size,size,3) and a.dtype==np.uint8
 np.testing.assert_array_equal(a,lidar_image(r,sensor,size))
data=Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))
splits=load_splits(data/'splits.json');selected=select_episodes(data,splits,('train',))
assert set(selected['train'])<=set(splits['train']) and set(selected['val'])<=set(splits['val'])
with tempfile.TemporaryDirectory() as temp:
 dst=Path(temp)/'derived';(dst/'meta').mkdir(parents=True)
 shutil.copyfile(data/'meta/magni_episodes.jsonl',dst/'meta/magni_episodes.jsonl')
 shutil.copyfile(data/'splits.json',dst/'splits.json')
 for variant in 'ABC':
  write_settings(dst/SETTINGS_FILE,VLASettings(VLAInputsConfig(variant=variant),EnvConfig.from_yaml().sensor_settings(),str(data)))
  result=subprocess.run([sys.executable,str(ROOT/'scripts/train_smolvla.py'),'--dataset',str(dst),'--out',str(Path(temp)/variant),'--dry-run'],cwd=ROOT,text=True,capture_output=True)
  assert result.returncode==0,result.stdout+result.stderr
  assert '225 training episodes' in result.stdout and 'lerobot/smolvla_base' in result.stdout
  print('PASS SmolVLA dry-run',variant,'225 train episodes; no weights loaded')
for p in (ROOT/'magni_il').rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
print('PASS KL analytic values, fully padded gradients, small LiDAR scans, backbone shapes, optimizer groups, warmup, executor errors/weights, deterministic LiDAR, ACT single-goal selection, syntax')
