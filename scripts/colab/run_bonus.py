"""
BONUS TASK driver, runs ON the Colab VM (GPU runtime). Inference only, no training.
Expects /content/code.tgz (made by launch_bonus.sh: scripts/ + TransMorph_repo/ + requirements.txt).

Steps: unpack -> install -> download OASIS data + weights (standard and Large) -> infer + eval both models
       -> scripts/compare.py -> /content/bonus_results.tgz (contains bonus/results/oasis/...)
"""
import os, subprocess, sys, tarfile

W = '/content/work'
OASIS_DATA, STD_W, LARGE_W = '1BdEaylMDpeXtyuX5QH8l_Ut4OgenKss4', '1FRDmfDreHBsvuYdCeUwauU80CWGsiUb7', '10CnukM9Li5Bh8X5rP_OvfkDio8Mgxj77'


def sh(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=W)


os.makedirs(W, exist_ok=True)
tarfile.open('/content/code.tgz').extractall(W)
sh(f'{sys.executable} -m pip install -q -r requirements.txt')

if not os.path.isdir(f'{W}/dataset/OASIS'):
    sh('mkdir -p dataset weights/OASIS/TransMorph weights/OASIS/TransMorph-Large')
    sh(f'gdown {OASIS_DATA} -O dataset/OASIS.zip && cd dataset && unzip -q -o OASIS.zip')
    sh(f'gdown {STD_W} -O weights/OASIS/TransMorph/')
    sh(f'gdown {LARGE_W} -O weights/OASIS/TransMorph-Large/')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv; find dataset -maxdepth 3 -type d | head -20; ls weights/OASIS/*')

test = subprocess.run("find dataset -type d -name Test | head -1", shell=True, capture_output=True, text=True, cwd=W).stdout.strip()
assert test, 'OASIS Test folder not found'

B = 'outputs/bonus'
for variant, folder in [('TransMorph', 'transmorph'), ('TransMorph-Large', 'transmorph-large')]:
    out = f'{B}/{folder}'
    sh(f'python scripts/oasis_infer.py --pkl_dir {test} --weights_dir weights/OASIS/{variant} --variant {variant} --out_dir {out} --save_images 3')
    sh(f'python scripts/oasis_eval.py --pkl_dir {test} --disp_dir {out}/task_03 --out_dir {out} --save_images 3')

# Results are copied to bonus/results/oasis/ so they are clearly the bonus-task outputs
sh('mkdir -p bonus/results/oasis')
for folder in ['transmorph', 'transmorph-large']:
    sh(f'mkdir -p bonus/results/oasis/{folder} && cp {B}/{folder}/*.csv bonus/results/oasis/{folder}/')
sh('python scripts/compare.py --models TransMorph=bonus/results/oasis/transmorph TransMorph-Large=bonus/results/oasis/transmorph-large --ref TransMorph --out_dir bonus/results/oasis')
sh('cat bonus/results/oasis/comparison.csv')

with tarfile.open('/content/bonus_results.tgz', 'w:gz') as t:
    t.add(f'{W}/bonus/results/oasis', arcname='bonus/results/oasis')
    t.add(f'{W}/{B}/transmorph-large/images', arcname='outputs/bonus/transmorph-large/images')
print('DONE')
