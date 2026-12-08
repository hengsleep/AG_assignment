import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from magni_il.policies.vla.policy import SmolVLAPolicyWrapper
from magni_il.config import EnvConfig,VLAInputsConfig
from magni_il.policies.vla.settings import VLASettings
settings=VLASettings(VLAInputsConfig(),EnvConfig.from_yaml().sensor_settings())
config=SimpleNamespace(device='cuda',chunk_size=50,n_action_steps=10)
policy=MagicMock();policy.config=config
with patch('lerobot.configs.policies.PreTrainedConfig.from_pretrained',return_value=config), \
     patch('lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy.from_pretrained',return_value=policy) as load, \
     patch('lerobot.policies.factory.make_pre_post_processors',return_value=(lambda x:x,lambda x:x)), \
     patch('magni_il.policies.vla.policy.find_settings',return_value=settings):
 wrapper=SmolVLAPolicyWrapper.from_checkpoint(Path('fixture'),device='cpu')
 assert load.call_args.kwargs['config'].device=='cpu'
 assert wrapper.n_action_steps==10
print('PASS checkpoint-loading API contract: CPU override before weight loading (mock weights)')
