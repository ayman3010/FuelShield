# FuelShield

**Jet-fuel budget hedging with oil options.** An airline faces a one-month fuel bill and a 1% premium budget. Can a neural network improve on the risk reduction from a fixed collar?

This source edition documents collaborative financial engineering research by Ayman, Ali, David and Haonan. The team developed the historical study. The [standalone demonstration](demo/README.md) uses a separate synthetic experiment. Licensed quotes, private files, presentation materials, trained checkpoints and account settings are excluded.

## Start with the synthetic experiment

~~~sh
cd demo
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
~~~

## Historical study

The five-input model was evaluated over 80 monthly expiries from January 2019 through August 2025. Each 95% expected shortfall estimate averages the four worst monthly budget overruns. These are the study's saved results under two pricing conventions.

| Policy | Midpoint 95% ES | Bid/ask 95% ES |
|---|---:|---:|
| Unhedged | 33.76% | 33.76% |
| At-the-money calls | 31.98% | 32.01% |
| Fixed collar | 25.01% | 25.10% |
| Neural network collar | 26.11% | 26.49% |

The fixed collar had the lowest tail loss under the standard strike constraints. Allowing the nearest listed put reversed the ranking at midpoint prices. The estimated 90% interval for the bid/ask difference between network and fixed collar runs from −0.35 to +3.87 percentage points, so the comparison is inconclusive. The study does not verify market depth, margin funding or actual fills.

## Read the pipeline

1. [Daily panel](src/cleaning/daily_panel.py), [option quotes](src/cleaning/options_clean.py) and [monthly decisions](src/cleaning/monthly_decisions.py) align fuel prices, USO and expiry calendars.
2. [NGARCH](src/models/ngarch.py) and [the simulator](src/models/simulator.py) model conditional volatility and generate joint scenarios for the proxy and jet fuel.
3. [The policy](src/models/policy.py) maps five state variables, including the 25-delta risk reversal, to the hedge ratio and two strikes, minimizing conditional tail loss over simulated paths.
4. [The backtest](src/evaluation/backtest.py) maps continuous decisions to listed contracts. It evaluates midpoint fills and separately buys at the ask and sells at the bid. [Strike sensitivity](src/evaluation/strike_sensitivity.py) examines the effect of the trading mandate.

Historical replication requires independently licensed OptionMetrics data and the local input files specified by the loaders in [common.py](src/common.py). The main requirements file records the research environment. The synthetic demo runs separately without these data.
