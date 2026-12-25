"""One declared reconstruction of the absent non-similar source (paper Table II)."""
from pathlib import Path
import random
import hashlib

def generate():
    rng = random.Random(2020)
    y = [0]*5000+[1]*5000
    rng.shuffle(y)
    lines = ['@relation reconstructed_non_similar','','@attribute 1 numeric','@attribute 2 numeric','@attribute class1 {0,1}','','@data']
    for label in y:
        m1,m2 = [(-2,-3),(-7,2)][label]
        lines.append(f'{rng.gauss(m1,1):.6g},{rng.gauss(m2,2**0.5):.6g},{label}')
    data = ('\n'.join(lines)+'\n').encode()
    path = Path('generated/NonSimilar.arff')
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes()!=data: raise RuntimeError(f'Unexpected existing data at {path}')
    path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), path)

if __name__ == '__main__': generate()
