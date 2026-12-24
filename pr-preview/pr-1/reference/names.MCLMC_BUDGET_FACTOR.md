# names.MCLMC_BUDGET_FACTOR

Factor between the adaptation budget and the step count that BlackJAX's MCLMC tuner takes.

`names.MCLMC_BUDGET_FACTOR: Final = 3`

BlackJAX reads that count as the length of the later sampling run and spends about a third of it on tuning.
