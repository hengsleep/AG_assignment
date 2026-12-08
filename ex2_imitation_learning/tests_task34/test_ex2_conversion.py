import os
import sys, tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from magni_il.data.windows_fixes import apply_windows_fixes
apply_windows_fixes()
from magni_il.config import VLAInputsConfig
from magni_il.dataset.episodes import open_dataset
from magni_il.policies.vla import dataset as module
from magni_il.data.schema import ACTION_KEY,STATE_KEY,TASK_KEY
from magni_il.policies.vla.settings import read_settings,SETTINGS_FILE
def main():
    src=Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos'))) if (Path(os.environ.get('MAGNI_TEST_DATA', str(ROOT/'data/team_human_ready_257' if (ROOT/'data/team_human_ready_257').exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))).exists() else ROOT/'data/magni_demos')))
    source=open_dataset(src)
    class FirstFrames:
     meta=source.meta
     def __len__(self):return 5
     def __getitem__(self,i):return source[i]
    module.open_dataset=lambda *a,**k:FirstFrames()
    with tempfile.TemporaryDirectory(prefix='vla_contract_') as temporary:
     for variant in 'ABC':
      dest=Path(temporary)/variant
      module.build_vla_dataset(src,dest,VLAInputsConfig(variant=variant,lidar_image_size=64),log=lambda x:None)
      ds=open_dataset(dest,repo_id='local/magni_vla')
      assert len(ds)==5
      for i in range(5):
       np.testing.assert_array_equal(ds[i][ACTION_KEY],source[i][ACTION_KEY])
       assert ds[i][TASK_KEY]==source[i][TASK_KEY]
      assert ds[0][STATE_KEY].numel()==(32 if variant=='C' else 2)
      assert read_settings(dest/SETTINGS_FILE).inputs.variant==variant
      print('PASS real LeRobot conversion roundtrip:',variant,flush=True)
      del ds
    print('TEST FIXTURE ONLY: five original human frames; not a new demonstration dataset')

if __name__ == '__main__':
    main()
