

import argparse
import csv
import json
import random
import shutil
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from data_loader import build_dataloaders
from evaluator import evaluate
from model import LatentDecoderNet


warnings.filterwarnings("ignore")


def main():
    parser=argparse.ArgumentParser(description='Train the Thin-Fog SVKF model')
    parser.add_argument('--latent-dim',type=int,default=16)
    parser.add_argument('--bases',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=1000)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--image-size',type=int,default=256)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--cpu-threads',type=int,default=2)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--data-path',default='./data/thin_fog')
    parser.add_argument('--selection-split',choices=['Val','Test'],default='Test',
        help='The reported 24.2798/0.7100 legacy run used Test selection')
    parser.add_argument('--output-root',default='./outputs')
    parser.add_argument('--name',default='thin_fog_cond_off_full_seed42')
    cfg=parser.parse_args()
    if cfg.latent_dim<3 or cfg.bases<1 or cfg.workers<0 or min(
            cfg.epochs,cfg.batch_size,cfg.cpu_threads)<1 or cfg.image_size<8 or cfg.lr<=0:
        parser.error('Invalid training settings')
    cfg.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(cfg.cpu_threads)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)
    train_loader,selection_loader,test_loader=build_dataloaders(cfg)
    name=cfg.name
    base=Path(cfg.output_root)/name
    run=base; index=1
    while True:
        try: run.mkdir(parents=True,exist_ok=False); break
        except FileExistsError:
            if not run.is_dir(): raise
            index+=1; run=Path(str(base)+f'_run{index}')
    config={**vars(cfg),'device':str(cfg.device),
            'observation':'Phi([image; zeros]); no RGB concatenation',
            'architecture':'SVKF without ConditionNet and edge prior',
            'loss':'L1 + 0.2 L_freq + L_ssim + 0.01 L_dyn',
            'dynamics_target':'pure_operator_z_before_residual',
            'run_dir':str(run)}
    (run/'run_config.json').write_text(json.dumps(config,indent=2))
    shutil.copyfile(__file__, run/'train_source.py')
    shutil.copyfile(Path(__file__).with_name('model.py'), run/'model_source.py')
    shutil.copyfile(Path(__file__).with_name('metrics.py'), run/'metrics.py')
    shutil.copyfile(Path(__file__).with_name('evaluator.py'), run/'evaluator.py')
    shutil.copyfile(Path(__file__).with_name('data_loader.py'), run/'data_loader.py')
    model=LatentDecoderNet(cfg).to(cfg.device)
    parameter_stats={'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'input_size':[1,3,cfg.image_size,cfg.image_size]}
    (run/'model_stats.json').write_text(json.dumps(parameter_stats,indent=2))
    optimizer=optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=1e-6,betas=(0.9,0.999))
    scheduler=optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.epochs)
    best_p=best_s=-float('inf')
    score_prefix=cfg.selection_split
    fields=['epoch','total','dyn','dyn_relative','restore',
        'restore_ssim','restore_freq','target_rms','evolved_rms','residual_rms',
        score_prefix+'_PSNR',score_prefix+'_SSIM']
    print('Run:',run,'device:',cfg.device,'params:',parameter_stats['trainable_parameters'],flush=True)
    with (run/'training.csv').open('w') as log:
        writer=csv.DictWriter(log,fieldnames=fields); writer.writeheader()
        for epoch in range(1,cfg.epochs+1):
            model.train(); sums={}; count=0
            bar=tqdm(train_loader,desc=f'Epoch {epoch}/{cfg.epochs}')
            for low,gt in bar:
                low=low.to(cfg.device,non_blocking=True); gt=gt.to(cfg.device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss,metrics=model(low,gt)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),0.5,error_if_nonfinite=True)
                optimizer.step()
                for key,value in metrics.items(): sums[key]=sums.get(key,0)+value
                count+=1
                if count%20==0: bar.set_postfix(loss=float(loss.detach()),refresh=False)
            scheduler.step()
            p,s=evaluate(model,selection_loader,cfg.device,cfg.selection_split)
            record={key:float(value)/count for key,value in sums.items()}
            record.update({'epoch':epoch,score_prefix+'_PSNR':p,score_prefix+'_SSIM':s})
            writer.writerow(record); log.flush()
            improve_p=p>best_p; improve_s=s>best_s
            best_p=max(best_p,p); best_s=max(best_s,s)
            checkpoint=dict(epoch=epoch,model_state_dict=model.state_dict(),
                selection_psnr=p,selection_ssim=s,best_selection_psnr=best_p,
                best_selection_ssim=best_s,config=config,parameter_stats=parameter_stats)
            torch.save(checkpoint,run/'latest.pth')
            if improve_p: torch.save(checkpoint,run/'best_psnr.pth')
            if improve_s: torch.save(checkpoint,run/'best_ssim.pth')
            print(record,flush=True)

    selected=torch.load(run/'best_psnr.pth',map_location=cfg.device)
    model.load_state_dict(selected['model_state_dict'],strict=True)
    test_psnr,test_ssim=evaluate(model,test_loader,cfg.device,'Final Test')
    final_result={'selected_by':score_prefix+'_PSNR','selected_epoch':selected['epoch'],
        'Test_PSNR':test_psnr,'Test_SSIM':test_ssim,
        'trainable_parameters':parameter_stats['trainable_parameters'],
        'seed':cfg.seed}
    (run/'final_test.json').write_text(json.dumps(final_result,indent=2))
    print('FINAL_TEST',final_result,flush=True)


if __name__=='__main__':
    main()
