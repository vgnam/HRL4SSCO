"""Post-hoc local supervision controls for normalized FiLM."""
import train_intact37 as t
if __name__=='__main__':
    audit=t.out/'film_controls'
    audit.mkdir(exist_ok=True)
    data=t.load_train(audit)
    logs=[];diag=[]
    for kind in t.film_controls:
        for seed in t.seeds:
            model,history=t.train(kind,seed,data)
            logs.extend(history)
            diag.extend(t.diagnostics(model,data,kind,seed))
            t.save('film_controls_losses.csv',logs);t.save('film_controls_train.csv',diag)
            t.torch.save(model.state_dict(),t.out/f'{kind}_{seed}.pt')
            print(diag[-2],flush=True)
    print('DONE')
