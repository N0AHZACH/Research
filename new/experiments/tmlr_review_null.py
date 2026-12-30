"""Input-independent token-route control and a longer, larger-data adaptation."""
from pathlib import Path
from types import SimpleNamespace

import torch
from . import train as training
from .tmlr_review_backend import ROOT, OUT
from . import tmlr_study as study
from . import evaluate as ev
from .tmlr_review_routes import corpus, score
from dlr.routing import get_layers

class TokenRandom(torch.nn.Module):
    def __init__(self, bank,seed):
        super().__init__()
        self.register_buffer("bank",bank)
        self.anchor=torch.nn.Parameter(torch.empty(0,device=bank.device),requires_grad=False)
        self.generator=torch.Generator(device=bank.device).manual_seed(seed)

    def forward(self,h,**kwargs):
        b,s=h.shape[:2]
        donor=torch.randint(len(self.bank),(b,s),device=h.device,generator=self.generator)
        gates=self.bank[donor,torch.arange(s,device=h.device)].float()
        return gates,None


def run(family="tiny",seed=42,target=30):
    frozen=study.read(ROOT/"protocol.json")
    model_id=study.load_study_model(frozen,family)
    folder=ROOT/f"{family}-{seed}"/f"dlr{target}"
    cfg=SimpleNamespace(**study.read(folder/"manifest.json")["config"])
    spec=study.arm(folder)
    loaded=ev.load_variant(dict(model_id=model_id,attention_implementation="sdpa",merge_lora=False),spec)
    loaded.model.eval()
    dc=training.DataConfig(dataset_name=study.DATA,revision=frozen["dataset_revision"])
    train_data,_=training.build_train_eval(loaded.tokenizer,dc)
    bank=[]
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(train_data,batch_size=4,collate_fn=training.collate):
            _,g=ev.routed_forward(torch,loaded,batch["input_ids"].cuda(),batch["attention_mask"].cuda())
            bank.append(g.bool())
    bank=torch.cat(bank)
    ev.cleanup_loaded(loaded)
    for name in ("random-token","longer"):
        directory=OUT/f"{name}-{family}-{seed}-{target}"
        directory.mkdir(exist_ok=True)
        if (directory/"test.json").exists():
            continue
        training.set_seed(seed)
        tok=training.load_tokenizer(model_id)
        base=training.wrap_lora(training.load_base_model(model_id,dtype=torch.bfloat16,device="cuda"),
                                rank=8,alpha=16,expanded=True)
        if name=="random-token":
            router=TokenRandom(bank.cuda(),seed)
        else:
            router=training.RouterMLP(base.config.hidden_size,len(get_layers(base))-cfg.always_keep).cuda()
            dc.num_lines=1200
            cfg.max_steps=1000
        train_data,eval_data=training.build_train_eval(tok,dc)
        result=training.train(base,router,train_data,eval_data,cfg,training.collate)
        study.save(directory/"train.json",dict(config=vars(cfg),num_lines=dc.num_lines,**result))
        base.save_pretrained(directory)
        tok.save_pretrained(directory)
        torch.save(router.state_dict(),directory/"router.pt")
        base.eval()
        router.eval()
        loaded=ev.LoadedVariant(name,"token_dlr",base,tok,router,cfg.always_keep)
        # Use the same sampled random vectors in paired native and shuffled calls.
        if name=="random-token":
            from .tmlr_pilot import shuffled_routes
            config=dict(device="cuda",batch_size=4,log_samples=True,perplexity=dict(dataset=study.DATA,
                config="wikitext-103-raw-v1",split="test",revision=frozen["dataset_revision"],
                samples=500,max_length=128,length_matched_batches=True))
            results={}
            for draw in study.DRAWS:
                for label in ("native","shuffle"):
                    router.generator.manual_seed(1000+draw)
                    transform=shuffled_routes(torch,draw) if label=="shuffle" else None
                    ppl,gates=ev.evaluate_perplexity(loaded,config,transform)
                    assert [x[0] for x in ppl["examples"]]==[h for _,h in frozen["splits"]["test"]]
                    results[f"{label}{draw}"]=dict(ppl=ppl,routing=gates)
                study.verify_shuffle(results[f"native{draw}"],results[f"shuffle{draw}"])
            study.save(directory/"test.json",results)
        else:
            with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                study.save(directory/"test.json",score(loaded,corpus(frozen,"full")[:500],False))
        ev.cleanup_loaded(loaded)
        del base,router
        torch.cuda.empty_cache()

if __name__=="__main__":
    run()
