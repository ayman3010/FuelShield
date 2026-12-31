# FuelShield

**Can a learned oil-option collar protect an airline’s fuel budget better than a fixed rule?** FuelShield tests two hedges when the price of jet fuel can move independently of the oil proxy.

This is an independent implementation for a portfolio, inspired by a collaborative financial engineering project. All scenarios and quotes are synthetic. The original team repository, empirical results and licensed data are excluded.

## Run locally

Use Python 3.11 or newer in a virtual environment.

~~~sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
~~~

## What the model learns

The airline buys fuel at the end of the month. It buys a call on the oil proxy and sells a put to help finance the premium. The short put can cost money if oil falls, even when jet fuel stays expensive.

A small PyTorch network observes oil volatility, independent fuel volatility and a factor governing implied volatility. It chooses a hedge ratio and both strikes. Training minimizes the average loss in the worst 5% of simulated paths for each market state.

- The net premium cannot exceed 1% of the fuel budget. A costly hedge is scaled down.
- The simulator prices each leg with a one-month Black–Scholes model at zero interest and adds a spread allowance.
- Evaluation rounds strikes to 2.5% increments of spot and sizes down to 1% increments of exposure. It uses a fresh random seed and 2,048 paths for each of 96 market states.

## Example run

The table shows mean conditional 95% expected shortfall as a fraction of the fuel budget. Lower is better. The example uses PyTorch 2.14 on CPU.

| Policy | Mean tail overrun |
|---|---:|
| Unhedged | 31.59% |
| Fixed collar, 105% call and 95% put | 20.41% |
| Learned collar | 21.02% |

The fixed rule wins by 0.61 percentage points on this simulation. The comparison highlights the cost of relying on a proxy hedge and the gap between continuous training and rounded execution. It does not establish how either hedge would perform with historical quotes, transaction sizes or margin requirements.

[Read the implementation](demo.py) or [inspect the tests](test_demo.py) for put–call parity, tail selection, zero exposure and the premium constraint after rounding.
