# FinMath Final Project: Full versus Threshold-Based Delta Hedging of Currency Futures Options under Transaction Costs and Limited Liquidity

Financial Mathematics project at HSE University. We compare full delta hedging with a five-lot threshold rule for a synthetic intraday call on Si, the USD/RUB futures contract traded on the Moscow Exchange. We first replay both rules on historical prices with orders filled at the next minute's open, then compare them in an agent-based order book where dealers compete for available lots and orders can fill partially.

## Group members

- [Meyzler Liya](https://github.com/kodallline) - Part 1, prepared the Si futures data, measured historical market properties and built the rules for fundamentalists, chartists and noise traders.
- [Samoilova Maria](https://github.com/merysamoylova) - Part 2, implemented Black–76 pricing, both hedge rules, the historical pilot and the GARCH forecast used in the extension.
- [Chistiakova Maria](https://github.com/mariachistiakova) - Part 3, built the market and its price–time order book, connected the agent and dealer rules and verified execution and settlement.
- [Rudko Sofia](https://github.com/Sophie-Rudko) - Part 4, designed and ran the experiments, calibrated the quote weight, tested the hypotheses and compared the rolling volatility estimate with GARCH.

## What we did

- **Data and historical pilot.** We checked and prepared 29,520 one-minute candles for SiZ5 and SiH6 in the 10:00–13:59 Moscow time window, then ran both hedge rules at two fee levels on 121 eligible sessions.
- **Market and execution.** We built one order book with 120 agents in six roles and 24 profiles. The execution log shows which lots were filled and how much of the remaining hedge gap came from the threshold rule, the price limit or the queue.
- **Calibration and validation.** We compared five quote weights on separate calibration seeds using five-minute SiZ5 volatility as the target. We fixed the selected weight at 0.55, compared market properties with SiH6 outside calibration and ran 30 paired comparisons with randomized chartist order direction.
- **Main experiment and extension.** We ran two hedge rules at two fees and five depth levels on 30 seeds per setting, for 600 main runs. We tested terminal hedge error, turnover and execution with Holm's correction, checked sensitivity to the main settings and compared the GARCH forecast with the rolling estimate in 60 additional runs.

## Main results

- At 1 bp per side and a depth multiplier of 1.00, the threshold rule reduced terminal hedge RMSE from 23.24 to 22.58 bp. The paired difference was 0.66 bp, with a 95% confidence interval of [0.48, 0.84]. Turnover was lower in all 30 pairs. In the historical pilot, the full hedge had lower RMSE at both fee levels on both contracts.
- For the full hedge at 1 bp, the mean fill rate rose from 4.16% to 12.02% as the depth multiplier went from 0.50 to 1.50. All three primary tests passed the 5% family-wise threshold after Holm's correction.
- On the independent study seeds, annualized five-minute market volatility was 7.00% versus the SiZ5 target of 8.55%. The market met the one-minute heavy-tail criterion on SiH6. Short-run return dependence and volume persistence still differed from the observed series.
- GARCH reduced RMSE for both rules in the simulated market. The confidence interval for the change in the gap between the two rules includes zero.

## Repository layout

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | The four notebooks, from data preparation to the final experiments |
| [data/](data/) | The original team data archive and the prepared outputs_liya.zip |
| [market_part3/](market_part3/) | The market, agent and dealer modules used by Part 4 |
| [results/pilot/](results/pilot/) | Historical pilot results, dealer profiles and dealer rules |
| [results/control/](results/control/) | The approved Part 3 control run |
| [results/reproduced/](results/reproduced/) | New exports created when Parts 1–3 are rerun |
| [results/experiments/](results/experiments/) | Saved runs, result tables, figures and the separate one-minute supplement |
| [report/](report/) | The final report |
| [presentation/](presentation/) | The presentation for the oral defence |

## How to run locally

### Set up VS Code

1. Extract the project archive and locate the Si_Hedge_Project_FinMath folder.
2. Open that folder in VS Code with **File → Open Folder**.
3. Install Python 3.12.
4. Install the **Python** and **Jupyter** extensions in VS Code.
5. Open a terminal in the project folder.
6. Set aside any .venv copied from another machine so you can create a local environment.

On macOS or Linux, run these lines one at a time.

```bash
python3.12 --version
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5 pandas==2.2.3 scipy==1.18.1 matplotlib==3.11.2 ipykernel==7.4.0
```

On Windows, run these lines in PowerShell.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 pandas==2.2.3 scipy==1.18.1 matplotlib==3.11.2 ipykernel==7.4.0
```

In each notebook you open, use **Select Kernel → Python Environments** and select the interpreter from the new .venv.

### Reproduce the saved study

1. Open [Part 4 - Si_Market_Part4.ipynb](notebooks/Si_Market_Part4.ipynb) using the environment above.
2. Check that results/experiments/study_f2969ced662e contains the manifest, garch_fit.csv and the cases folder.
3. If that folder is missing, extract the full study_f2969ced662e.zip into results/experiments/.
4. Keep the saved mode set to `study` in **Set the experiment before comparing the hedges**.
5. Run all cells from the top. The notebook reads matching saved runs, runs any missing cases and rebuilds the tables and figures.
6. Open study_f2969ced662e_outputs.zip in results/experiments/ for the main tables and figures.
7. Open study_f2969ced662e_supplement in the same folder for the one-minute extreme-move tables.

The project already includes the inputs and market modules that Part 4 reads. For a short technical check, set the mode to `preview` and run all cells from the top. Preview results go into a separate folder. To return to the reported results, switch back to `study` and run the notebook from the top again.

### Rebuild Parts 1–3

1. Run [Part 1 - Liya_Si_data_and_calibration.ipynb](notebooks/Liya_Si_data_and_calibration.ipynb) to prepare the data again. Its new exports go into results/reproduced/part1/.
2. Run [Part 2 - Masha_Si_hedging_final.ipynb](notebooks/Masha_Si_hedging_final.ipynb) to reproduce the historical pilot. It reads the approved data archive and writes new files into results/reproduced/part2/.
3. Run [Part 3 - Si_Market_Part3_Masha.ipynb](notebooks/Si_Market_Part3_Masha.ipynb) to rebuild the market modules and repeat the control checks. The new control archive goes into results/reproduced/.

## Data

The team archive contains the original Moscow Exchange ISS candles. The prepared archive contains the two contract series, the data-quality checks, the volatility inputs and the historical market statistics. SiZ5 covers 19 September to 17 December 2025 and provides the calibration target. SiH6 covers 19 December 2025 to 18 March 2026 and provides the comparison after calibration. We calculate returns within each session and use the same intraday window for both contracts.
