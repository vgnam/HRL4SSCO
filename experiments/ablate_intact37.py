"""Bilinear controls, using the same RNG and the same candidates."""
import train_intact37 as t
if __name__=='__main__':
    audit=t.out/'ablation'
    audit.mkdir(exist_ok=True)
    data=t.load_train(audit)
    logs=[];diag=[]
    for kind in t.ablations:
        for seed in t.seeds:
            model,history=t.train(kind,seed,data)
            logs.extend(history)
            diag.extend(t.diagnostics(model,data,kind,seed))
            t.save('ablation_losses.csv',logs);t.save('ablation_train.csv',diag)
            t.torch.save(model.state_dict(),t.out/f'{kind}_{seed}.pt')
            print(diag[-2],flush=True)
    print('DONE')
