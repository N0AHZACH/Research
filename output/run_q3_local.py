"""Run the pinned evaluation locally, retrying CUDA OOMs with less VRAM."""
import base64, hashlib, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

project = Path(__file__).resolve().parent.parent
retrain = "--retrain-44" in sys.argv
work = project / ("output/q3-local-retrained44" if retrain else "output/q3-local")
work.mkdir(exist_ok=True)
nb = json.loads((project/"output/Qwen3B-T4-controls.ipynb").read_text(encoding="utf8"))
cell = "".join(nb["cells"][2]["source"])
with zipfile.ZipFile(io.BytesIO(base64.b64decode(cell.split("payload = '")[1].split("'")[0]))) as z:
    z.extractall(work)
# Attach LoRA before dispatch so its weights travel with each decoder block.
evaluator = work/"new/experiments/evaluate.py"
gpu_source = source = evaluator.read_text(encoding="utf8")
old_load = '''    if not dispatched:
        base = base.to(device)
    peft_model = PeftModel.from_pretrained(base, variant["checkpoint"])'''
assert source.count(old_load) == 1
source = source.replace(old_load, '''    from accelerate import dispatch_model
    peft_model = PeftModel.from_pretrained(base, variant["checkpoint"], torch_device="cpu")
    layers = model_layers(peft_model)
    cpu_blocks = {id(block) for block in layers[-8:]}
    placement = {name: "cpu" for name, module in peft_model.named_modules()
                 if id(module) in cpu_blocks}
    assert len(placement) == 8
    for name, _ in peft_model.named_parameters():
        if not any(name.startswith(prefix + ".") for prefix in placement):
            placement[name.rsplit(".", 1)[0]] = 0
    for name, _ in peft_model.named_buffers():
        if not any(name.startswith(prefix + ".") for prefix in placement):
            placement[name.rsplit(".", 1)[0]] = 0
    peft_model = dispatch_model(peft_model, device_map=placement, main_device=0)
    assert next(layers[-1].parameters()).is_meta and next(layers[0].parameters()).is_cuda
    print("CPU offload active for the last 8 decoder blocks", flush=True)''')
compile(source,str(evaluator),"exec")
batch_sources = {}
for name in ("tmlr_same_token_pilot","tmlr_review_controls_extra"):
    path = work/f"new/experiments/{name}.py"
    code = path.read_text(encoding="utf8")
    if name.endswith("pilot"):
        check = "np.testing.assert_allclose(losses,[r[2] for r in reference],rtol=1e-5,atol=1e-4)"
        assert code.count(check) == 1
        code = code.replace(check, '''import hashlib
        assert [hashlib.sha256(t.encode()).hexdigest() for _,_,t in rows] == [r[0] for r in reference]
        t4 = np.asarray([r[2] for r in reference])
        assert np.isfinite(losses).all() and np.isfinite(t4).all()
        batch_size = max(map(len,batches))
        gpu = torch.cuda.get_device_name()
        audit = dict(gpu=gpu, batch_size=batch_size, torch_version=str(torch.__version__),
                     t4_max_abs_passage_nll=float(np.max(np.abs(losses-t4))),
                     local_minus_t4_nats_per_token=float((losses-t4).sum()/n.sum()))
        print("Native baseline audit",audit,flush=True)
        baseline = out/f"local-native-{family}-{seed}-{target}-b{batch_size}.json"
        if baseline.exists():
            local = study.read(baseline)
            assert local["audit"]["gpu"] == gpu
            np.testing.assert_allclose(losses,local["losses"],rtol=1e-5,atol=1e-4)
        else:
            for batch in batches:
                gates_again, repeat, _ = forward(batch)
                np.testing.assert_array_equal(gates_again,bank[batch])
                np.testing.assert_allclose(losses[batch],repeat,rtol=1e-5,atol=1e-4)
            study.save(baseline,dict(audit=audit,losses=losses.tolist()))''')
        code = code.replace("study.save(path,result)", 'result["native_baseline_audit"] = audit\n        study.save(path,result)')
    old = "data.attention_mask.tolist()," + (" 4)" if name.endswith("pilot") else "4)")
    assert old in code
    batch_sources[path] = (code,old)
runner = work/"run_checks.py"
code = runner.read_text().replace('/content/drive/MyDrive/TMLR-T4-FP16-v1','.')
code = code.replace('Verified all six original checkpoints','Verified available original checkpoints')
runner.write_text(code)
root = work/"tmlr-extension-qwen3b"
root.mkdir(exist_ok=True)
sources = [project/"T4-measurements"/root.name,*project.glob("TMLR-T4-*/TMLR-T4-*/tmlr-extension-qwen3b")]
for name in ("protocol.json","model.json"):
    shutil.copyfile(sources[0]/name,root/name)
expected = json.loads((work/"expected.json").read_text())
ready = []
if retrain:
    training = work/"training"
    training.mkdir(exist_ok=True)
    cell = "".join(json.loads((project/"output/Qwen3B-500.ipynb").read_text(encoding="utf8"))["cells"][2]["source"])
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(cell.split("payload = '")[1].split("'")[0]))) as z:
        z.extractall(training)
    recipe = '''from pathlib import Path
from huggingface_hub import snapshot_download
from new.experiments import tmlr_study as study
root = Path("../tmlr-extension-qwen3b").resolve()
pin = study.read(root/"model.json")
model = snapshot_download(pin["repo"],revision=pin["revision"],allow_patterns=["*.safetensors","*.json","*.txt","*.model","*.jinja"])
folder = root/"qwen3b-44"
folder.mkdir(exist_ok=True)
for target in (30,50):
    path = study.fit(folder,f"dlr{target}",model,study.read(root/"protocol.json"),44,f"token_dlr_{target}",steps=500)
    assert study.read(path/"manifest.json")["precision"] == "torch.float16"
'''
    compile(recipe,"seed44","exec")
    if "--check" in sys.argv:
        print("Validated retraining setup")
        sys.exit(0)
    subprocess.run([sys.executable,"-u","-c",recipe],cwd=training,check=True)
for seed in ((44,) if retrain else (42,43,44)):
    missing = []
    for target in (30,50):
        rel = Path(f"qwen3b-{seed}/dlr{target}")
        if retrain:
            expected[(rel/"hashes.json").as_posix()] = json.loads((root/rel/"hashes.json").read_text())
            shutil.copyfile(sources[0]/rel.parent/f"native{target}.json",root/rel.parent/f"native{target}.json")
            continue
        (root/rel).mkdir(parents=True,exist_ok=True)
        for name in ("tokenizer.json","tokenizer_config.json"):
            shutil.copyfile(sources[0]/rel/name,root/rel/name)
        shutil.copyfile(sources[0]/rel.parent/f"native{target}.json",root/rel.parent/f"native{target}.json")
        for name,digest in expected[(rel/"hashes.json").as_posix()].items():
            for src in [root,*sources]:
                p = src/rel/name
                if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest:
                    if src!=root:
                        shutil.copyfile(p,root/rel/name)
                    break
            else:
                missing.append(str(rel/name))
    if missing:
        print("Missing or mismatched",missing)
    else:
        ready.append(seed)
print("Verified seeds",ready,flush=True)
assert ready
(work/"expected.json").write_text(json.dumps({k:v for k,v in expected.items() if int(k.split("/")[0][-2:]) in ready}))
runner.write_text(code.replace("for seed in study.SEEDS:",f"for seed in {ready}:"))
compile(runner.read_text(),str(runner),"exec")
profiles = [(2,gpu_source),(1,gpu_source),(1,source)]
def configure(index):
    batch, loader = profiles[index]
    evaluator.write_text(loader,encoding="utf8")
    for path,(original,pattern) in batch_sources.items():
        edited = original.replace(pattern,f"data.attention_mask.tolist(),{batch})")
        compile(edited,str(path),"exec")
        path.write_text(edited,encoding="utf8")
    print("Batch",batch,"GPU only" if index < 2 else "CPU offload",flush=True)

if "--check" in sys.argv:
    for index in (2,1,0):
        configure(index)
else:
    for key in ("HF_HUB_OFFLINE","HF_DATASETS_OFFLINE","TRANSFORMERS_OFFLINE"):
        os.environ.pop(key,None)
    index = 0
    configure(index)
    for mode in ("matched","controls"):
        while True:
            oom = False
            with subprocess.Popen([sys.executable,"-u",runner.name,mode],cwd=work,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors="replace") as proc:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    oom |= "cuda out of memory" in line.lower() or "torch.cuda.OutOfMemoryError" in line
            if proc.returncode == 0:
                break
            if not oom or index == len(profiles)-1:
                raise subprocess.CalledProcessError(proc.returncode,proc.args)
            index += 1
            configure(index)
    print("Completed seeds",ready,work/"qwen3b-controls-v1")
