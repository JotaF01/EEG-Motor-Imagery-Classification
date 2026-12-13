import copy
import json
import random
import time
from collections import deque
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from datacharger import PAPER_GENOME,load_subject,train_and_score

SEARCH_SUBJECT = [7,20,8]
POP_SIZE = 8
SAMPLE_SIZE = 3
CYCLES = 60
SEARCH_EPOCHS = 20
SEED = 0
FILTERS = [8,16,32,64]
KERNELS = [3,5,7]
LSTM_UNITS = [0,32,64,100]
DENSE_UNITS = [32,50,100]
DROPOUTS = [0.25,0.5]
MAX_CONV = 3
MAX_DENSE = 2

OPERATIONS = ["conv_filters","conv_kernel","add_conv","remove_conv","lstm","add_sense","remote_dense","dropout"]

def mutate(genome,rng):
    while True:
        child = copy.deepcopy(genome)
        op = rng.choice(OPERATIONS)
        if op == "conv_filters":
            block = rng.choice(child["conv"])
            block["f"] = rng.choice(FILTERS)
        elif op == "add_conv" and len(child["conv"])<MAX_CONV:
            child["conv"].append({"f":rng.choice(FILTERS), "k": rng.choice(KERNELS)})

        elif op == "conv_kernel":
            block =rng.choice(child["conv"])
            block["k"] =rng.choice(KERNELS)
        elif op == "remove_conv" and len(child["conv"])>1:
            child["conv"].pop(rng.randrange(len(child["conv"])))
        elif op =="lstm":
            child["lstm"]=rng.choice(LSTM_UNITS)
        elif op =="dropout":
            child["dropout"]=rng.choice(DROPOUTS)
        elif op == "add_dense" and len(child["dense"])<MAX_DENSE:
            child["dense"].append(rng.choice(DENSE_UNITS))
        elif op =="remove_dense" and child["dense"]:
            child["dense"].pop(rng.randrange(len(child["dense"])))
        if child != genome:
            return child, op

print("Charging searching subjects...")
DATA = {s: load_subject(s)for s in SEARCH_SUBJECT}
_cache = {}

def fitness(genome):
    key = json.dumps(genome,sort_keys=True)
    if key not in _cache:
        scores = []
        for X,y in DATA.values():
            cv = StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
            for tr, va in cv.split(X,y):
                scores.append(train_and_score(genome,X[tr],y[tr],X[va],y[va],epochs=SEARCH_EPOCHS,seed=SEED))
        _cache[key] = float(np.mean(scores))
    return _cache[key]

def regularized_evolutiuon(rng):
    population =deque()
    history = []

    start =[PAPER_GENOME]+[mutate(PAPER_GENOME,rng)[0]for _ in range(POP_SIZE-1)]
    for genome in start:
        score = fitness(genome)
        population.append((genome,score))
        history.append({"genome":genome,"fitness":score,"op":"initial"})
        print(f"[initial{len(history)}/{POP_SIZE}]fitness={score:.3f}")

    for cycle in range(1, CYCLES+1):
        sample = rng.sample(list(population),SAMPLE_SIZE)
        parent, parent_fit = max(sample, key=lambda m: m[1])
        child, op = mutate(parent,rng)
        score = fitness(child)
        population.append((child,score))
        population.popleft()
        history.append({"genome":child,"fitness":score,"op":op})
        print(f"[ciclo{cycle}/{CYCLES}]{op:>13} fitness = {score:.3f}")
    return history

if __name__=="__main__":
    t0 = time.time()
    history = regularized_evolutiuon(random.Random(SEED))
    best = max(history,key=lambda r: r["fitness"])
    Path("results").mkdir(exist_ok=True)
    Path("results/evolution_history.json").write_text(json.dumps(history,indent=2))
    Path("results/best_genome.json").write_text(json.dumps(best["genome"],indent=2))
    paper_fit = history[0]["fitness"]
    print("\n==========")
    print(f"Fitness design paper: {paper_fit:.3f}")
    print(f"Best fitness found: {best['fitness']:.3f}")
    print(f"Best genome:{best['genome']}")
    print(f"Time total: {(time.time()-t0)/60:.1f}min")