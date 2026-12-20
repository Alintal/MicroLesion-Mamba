from pathlib import Path
import numpy as np,torch
A=Path('private/archives/Mamba论文_会后补充实验归档_1215/03_分种子权重')
for s in [17,7,27]:
 root=A/f'seed{s}/PTH'
 state=torch.load(root/f'B4_{s}.pth',map_location='cpu',weights_only=True);prefix='modules_by_stage.3.local_evidence.'
 np.savez(f'origpars{s}.npz',**{k[len(prefix):]:v.detach().double().numpy() for k,v in state['model_state_dict'].items() if k.startswith(prefix) and k[len(prefix):] in ['feature_mean','feature_scale','coefficient','intercept']})
