# Repetition caps in a toy data mixing problem

On synthetic data, a mix chosen from a predictor that never sees repetition asks for more and more repeats of small domains as the budget grows, and a cap on epochs per domain changes how much true loss that costs.

Inspired by Chen et al., Olmix: A Framework for Data Mixing Throughout LM Development (arXiv:2602.12237). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/toy-mixing-repetition-caps-2237/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Most epochs asked by uncapped plan, budget 100 (epochs) | 4.614 |
| Most epochs asked by uncapped plan, budget 1000 (epochs) | 46.078 |
| Most epochs asked by best mix, budget 1000 (epochs) | 9.675 |
| Gap with no cap, budget 100 (% of reducible loss) | 0.3667 |
| Gap with no cap, budget 1000 (% of reducible loss) | 4.4111 |
| Gap with cap of 1 epoch, budget 1000 (% reducible loss) | 11.347 |
| Best epoch cap, budget 100 (epochs) | 3.0 |
| Best epoch cap, budget 1000 (epochs) | 8.0 |
| Gap with best cap, budget 1000 (% of reducible loss) | 0.664 |
| Jittered toy worlds checked (count) | 6 |
| Jittered worlds where a cap helped (count) | 6 |
| Median best cap across jittered worlds (epochs) | 7.0 |

- In this toy, the plan chosen by the repetition-free predictor barely changed with budget (weight drift 4.3e-04 between budgets 100 and 1000), so its heaviest domain went from 4.61 epochs at budget 100 to 46.08 epochs at budget 1000, while the best mix asked for at most 9.67.
- Following that uncapped plan cost more as the budget grew. Its gap to the best mix rose from 0.367% of reducible loss at budget 100 to 4.411% at budget 1000.
- A strict cap of 1 epoch per domain did worse than no cap at every budget (1.835%, 4.154% and 11.347%), because it throws away too much of the small, valuable domains.
- A moderate cap worked best in this toy: a cap of 3 at budget 100 (gap 0.120%), 4 at budget 300 (gap 0.113%) and 8 at budget 1000 (gap 0.664%).
- In 6 randomly jittered toy worlds at budget 1000, a cap helped in 6/6, with best caps between 6.0 and 12.0 (median 7.0).

## Limits

- Everything is synthetic. The five domains, three tasks and the loss formula are made up by the code, so none of this is real training data or real model behavior.
- This is a small analytic toy with one base world and only 6 jittered variants, so the specific best caps should not be read as general advice.
- It illustrates an idea from the paper in a simplified setting. It does not test, reproduce or evaluate the paper's own method or results.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
