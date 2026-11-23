# SwCirc

Reference implementation for the undergraduate thesis *Identificação de
algoritmos iterativos como morfismos em uma categoria diferencial reversa de
circuitos chaveados* (Jesiel Emerim Schardosim, Computer Engineering, UFSC
Araranguá), advised by Dr. Eugênio Simão.

A trained neural network stores in weight matrices what it has learnt, from which
one can neither read off the rule applied nor guarantee that it works beyond the
training data. This work addresses that problem in the case of iterative
algorithms, those in which a single step is repeated until the halting condition
is reached. The algorithm is represented as a morphism of a category in which
branching and arithmetic coexist, trained by descent, and from it an exact
integer program is extracted. The recovered programs read directly as the target
algorithms, with no further interpretation.

Four tasks are covered, namely copying, greatest common divisor by Euclid's
algorithm, the Fibonacci recurrence, and the multiplicative inverse by
Newton–Raphson.

## Install and run

```bash
pip install -r requirements.txt

python run_examples.py        # train, extract and report all four, end to end
python certify.py verify      # check the extracted claims against the thesis
```

Checkpoints are not in the repository, being regenerated artifacts and not
source, so `verify` reports the claims that need no trained weights and skips the
rest. A short list is expected, not a failure. To reproduce all of them:

```bash
python certify.py checkpoint   # ~8 min, writes ckpt/*.pt
python certify.py verify
```

`thesis_notebook.ipynb` reproduces the numbers the thesis quotes, and is written
in Brazilian Portuguese, matching the thesis; the code is in English.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
