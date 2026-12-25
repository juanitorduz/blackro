# names.MCLMC_PRECONDITIONER_DIVISOR

Divisor of the extra steps that BlackJAX's MCLMC tuner takes for the preconditioner.

`names.MCLMC_PRECONDITIONER_DIVISOR: Final = 3`

With `diagonal_preconditioning` the tuner adds one step for every three of its second stage. [mclmc_adaptation()](../reference/adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation) counts them in its budget.
